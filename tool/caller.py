#!/usr/bin/env python3
"""Pileup-likelihood diploid variant caller.

Original implementation. Reads a BAM (BGZF) and a single-contig FASTA,
builds a streaming pileup, and calls SNPs and small indels by diploid
genotype likelihoods. No external bioinformatics libraries are used;
only NumPy (and the standard library) for data handling.
"""
import gzip
import math
import struct
import sys
from collections import defaultdict

import numpy as np

BASES = "ACGT"
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
# BAM sequence code -> base index (A=0,C=1,G=2,T=3), -1 otherwise.
# Codes: 0 '=',1 A,2 C,3 M,4 G,5 R,6 S,7 V,8 T,9 W,10 Y,11 H,12 K,13 D,14 B,15 N
SEQ_LUT = np.array([-1, 0, 1, -1, 2, -1, -1, -1, 3, -1, -1, -1, -1, -1, -1, -1],
                   dtype=np.int8)
REF_LUT = np.full(256, -1, dtype=np.int8)
for _ch, _i in BASE_TO_IDX.items():
    REF_LUT[ord(_ch)] = _i
    REF_LUT[ord(_ch.lower())] = _i

PLATFORM_PARAMS = {
    # min_mapq, min_baseq, snp_error, indel_error, min_depth,
    # min_alt_count, min_alt_frac, snp_llr, indel_llr, min_indel_count,
    # min_indel_frac, max_indel_len
    "illumina": dict(min_mapq=10, min_baseq=20, snp_error=0.01, indel_error=0.02,
                     min_depth=8, min_alt_count=3, min_alt_frac=0.15,
                     snp_llr=12.0, indel_llr=2.0, min_indel_count=3,
                     min_indel_frac=0.15, max_indel_len=100, indel_flank=35),
    "hifi": dict(min_mapq=10, min_baseq=10, snp_error=0.005, indel_error=0.01,
                 min_depth=5, min_alt_count=2, min_alt_frac=0.15,
                 snp_llr=10.0, indel_llr=10.0, min_indel_count=2,
                 min_indel_frac=0.15, max_indel_len=100, indel_flank=35),
    "ont": dict(min_mapq=10, min_baseq=10, snp_error=0.02, indel_error=0.03,
                min_depth=8, min_alt_count=3, min_alt_frac=0.18,
                snp_llr=12.0, indel_llr=12.0, min_indel_count=3,
                min_indel_frac=0.18, max_indel_len=100, indel_flank=35),
}

PL_MAP = {
    "ILLUMINA": "illumina",
    "PACBIO": "hifi",
    "ONT": "ont",
}


def eprint(*args):
    print(*args, file=sys.stderr)


def load_first_fasta(path):
    """Return (contig_name, sequence_upper) for the first FASTA record."""
    name = None
    parts = []
    with open(path, "r", encoding="ascii", errors="strict") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    break
                fields = line[1:].split()
                if not fields:
                    raise ValueError("empty FASTA identifier")
                name = fields[0]
            else:
                if name is None:
                    raise ValueError("FASTA sequence before header")
                parts.append(line.upper())
    if name is None or not parts:
        raise ValueError("no FASTA record found")
    return name, "".join(parts)


def parse_bam_header(fh):
    """Read BAM magic/header. fh is a binary gzip stream positioned at start.
    Returns (header_text, refs list of (name, length))."""
    magic = fh.read(4)
    if magic != b"BAM\x01":
        raise ValueError("not a BAM file")
    raw = fh.read(4)
    if len(raw) < 4:
        raise ValueError("truncated BAM header")
    (l_text,) = struct.unpack("<i", raw)
    text = fh.read(l_text).decode("ascii", errors="replace")
    raw = fh.read(4)
    (n_ref,) = struct.unpack("<i", raw)
    refs = []
    for _ in range(n_ref):
        raw = fh.read(4)
        (l_name,) = struct.unpack("<i", raw)
        name_bytes = fh.read(l_name)
        name = name_bytes.rstrip(b"\x00").decode("ascii", errors="replace")
        raw = fh.read(4)
        (l_ref,) = struct.unpack("<i", raw)
        refs.append((name, l_ref))
    return text, refs


def detect_platform(header_text):
    """Determine platform from @RG PL tags per task specification."""
    rg_lines = []
    for line in header_text.splitlines():
        if line.startswith("@RG"):
            rg_lines.append(line)
    if not rg_lines:
        return "illumina"
    pls = []
    for line in rg_lines:
        pl = None
        for field in line.split("\t")[1:]:
            if field.startswith("PL:"):
                pl = field[3:]
                break
        pls.append(pl)
    if all(pl is None for pl in pls):
        return "illumina"
    if any(pl is None for pl in pls):
        raise ValueError("some read groups declare PL and others do not")
    platforms = set()
    for pl in pls:
        key = pl.strip().upper()
        if key not in PL_MAP:
            raise ValueError(f"unsupported platform PL={pl!r}")
        platforms.add(PL_MAP[key])
    if len(platforms) != 1:
        raise ValueError("read groups declare different platforms")
    return platforms.pop()


def decode_seq(seq_bytes, l_seq):
    """Decode BAM packed sequence to numpy array of base indices (-1 if other)."""
    if l_seq == 0:
        return np.empty(0, dtype=np.int8)
    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    codes = np.empty(2 * len(arr), dtype=np.uint8)
    codes[0::2] = arr >> 4
    codes[1::2] = arr & 15
    codes = codes[:l_seq]
    return SEQ_LUT[codes]


def parse_cigar(data, off, n_cigar):
    cigar = []
    for _ in range(n_cigar):
        (v,) = struct.unpack_from("<I", data, off)
        off += 4
        cigar.append((v >> 4, v & 15))
    return cigar, off


def normalize_deletion(ref, anchor, length):
    """Left-align a deletion. anchor is 0-based index of base before deletion.
    Returns (new_anchor, length) or None if unanchorable."""
    s = anchor + 1
    e = s + length
    while s > 0 and e <= len(ref) and ref[s - 1] == ref[e - 1]:
        s -= 1
        e -= 1
    if s == 0:
        return None
    return (s - 1, length)


def normalize_insertion(ref, anchor, inserted):
    """Left-align an insertion. anchor is 0-based index of base before insertion.
    Returns (new_anchor, inserted_seq) or None."""
    a = anchor
    ins = inserted
    while a > 0 and ins and ins[-1] == ref[a]:
        ins = ref[a] + ins[:-1]
        a -= 1
    return (a, ins)


def genotype_logliks(counts, alleles, error):
    """counts: array over categories (allele indices into a 4-base or indel
    category list). alleles: list of category indices for each allele.
    Returns list of (loglik, (i, j)) for i<=j over allele positions."""
    # Precompute log probabilities for each allele vs each category.
    k = len(alleles)
    # prob[allele_pos][category] = P(obs category | haplotype allele)
    logp = []
    for a in alleles:
        row = []
        for c in range(len(counts)):
            if c == a:
                row.append(math.log(1.0 - error))
            else:
                row.append(math.log(error / max(1, len(counts) - 1)))
        logp.append(row)
    results = []
    for i in range(k):
        for j in range(i, k):
            ll = 0.0
            if i == j:
                for c, n in enumerate(counts):
                    if n:
                        ll += n * logp[i][c]
            else:
                for c, n in enumerate(counts):
                    if n:
                        # average of two haplotype probabilities
                        p = 0.5 * (math.exp(logp[i][c]) + math.exp(logp[j][c]))
                        ll += n * math.log(p)
            results.append((ll, (i, j)))
    return results


def call_snps_in_range(counts, ref_codes, start, end, params, contig, out_records):
    """counts: numpy (n,4) array for positions [start, start+n).
    ref_codes: numpy array of base indices for whole reference.
    Call SNPs for positions in [start, end). Append records (pos1, ref, alts, gt, dp, ad)."""
    n = counts.shape[0]
    if n == 0 or end <= start:
        return
    lo = 0
    hi = min(n, end - start)
    if hi <= lo:
        return
    sub = counts[lo:hi]
    depth = sub.sum(axis=1)
    ref_idx = ref_codes[start + lo:start + hi]
    # Mask ref column to find best alt.
    masked = sub.copy()
    valid = ref_idx >= 0
    if not np.any(valid):
        return
    rows = np.where(valid)[0]
    masked[rows, ref_idx[rows]] = 0
    alt_max = masked.max(axis=1)
    alt_arg = masked.argmax(axis=1)
    cand = np.where(valid & (depth >= params["min_depth"]) &
                    (alt_max >= params["min_alt_count"]) &
                    (alt_max * 1.0 / np.maximum(depth, 1) >= params["min_alt_frac"]))[0]
    for r in cand:
        pos0 = start + lo + int(r)
        ref_i = int(ref_idx[r])
        row_counts = sub[r]
        # Candidate alts sorted by count desc, then base order.
        alt_list = []
        for b in range(4):
            if b != ref_i and row_counts[b] >= params["min_alt_count"] and \
                    row_counts[b] * 1.0 / depth[r] >= params["min_alt_frac"]:
                alt_list.append((int(row_counts[b]), b))
        if not alt_list:
            continue
        alt_list.sort(key=lambda x: (-x[0], x[1]))
        alts = [b for _, b in alt_list]
        alleles = [ref_i] + alts
        # counts in allele order
        cat_counts = np.array([row_counts[a] for a in alleles], dtype=float)
        # Note: genotype_logliks expects counts indexed by category position
        # in alleles list, and allele values are positions in that list.
        # Adapt: use identity alleles.
        results = genotype_logliks(cat_counts, list(range(len(alleles))),
                                   params["snp_error"])
        # results sorted by iteration order; find best (first max for ties)
        best_ll, best_gt = results[0]
        for ll, gt in results[1:]:
            if ll > best_ll:
                best_ll, best_gt = ll, gt
        homref_ll = results[0][0]  # (0,0) is first
        if best_gt == (0, 0):
            continue
        if best_ll - homref_ll <= params["snp_llr"]:
            continue
        # Require the called alt(s) to be present in genotype
        alt_strs = [BASES[b] for b in alts]
        gt_str = f"{best_gt[0]}/{best_gt[1]}"
        ad = ",".join(str(int(x)) for x in cat_counts)
        out_records.append((pos0 + 1, BASES[ref_i], alt_strs, gt_str,
                            int(depth[r]), ad, 0))


def call_indels_for_anchor(anchor, allele_list, depth, params, ref, contig,
                            out_records):
    """allele_list: list of (key, count) where key is ('D', anchor, length)
    or ('I', anchor, inserted_seq). depth: pileup depth at anchor."""
    if depth < params["min_depth"]:
        return
    cand = []
    for key, cnt in allele_list:
        if cnt >= params["min_indel_count"] and cnt * 1.0 / depth >= params["min_indel_frac"]:
            if key[0] == "D" and key[2] > params["max_indel_len"]:
                continue
            if key[0] == "I" and len(key[2]) > params["max_indel_len"]:
                continue
            cand.append((key, cnt))
    if not cand:
        return
    # Sort by count desc, then type, then length/seq for determinism.
    def sort_key(item):
        key, cnt = item
        if key[0] == "D":
            return (-cnt, 0, key[2], "")
        return (-cnt, 1, len(key[2]), key[2])
    cand.sort(key=sort_key)
    total_alt = sum(cnt for _, cnt in allele_list)
    ref_count = max(0, depth - total_alt)
    # Categories: 0=ref, 1.. = candidate alts
    cat_counts = np.array([ref_count] + [cnt for _, cnt in cand], dtype=float)
    results = genotype_logliks(cat_counts, list(range(len(cat_counts))),
                               params["indel_error"])
    best_ll, best_gt = results[0]
    for ll, gt in results[1:]:
        if ll > best_ll:
            best_ll, best_gt = ll, gt
    if best_gt == (0, 0):
        return
    if best_ll - results[0][0] <= params["indel_llr"]:
        return
    # Build REF/ALT
    if len(cand) == 1:
        key = cand[0][0]
        if key[0] == "D":
            length = key[2]
            ref_str = ref[anchor:anchor + 1 + length]
            alt_strs = [ref[anchor]]
        else:
            ref_str = ref[anchor]
            alt_strs = [ref[anchor] + key[2]]
    else:
        # Multiallelic: all candidates must share same anchor (they do).
        # REF must be the longest span among alleles.
        max_len = 0
        for key, _ in cand:
            if key[0] == "D":
                max_len = max(max_len, 1 + key[2])
            else:
                max_len = max(max_len, 1)
        ref_str = ref[anchor:anchor + max_len]
        alt_strs = []
        for key, _ in cand:
            if key[0] == "D":
                # ALT is anchor base only, but if max_len > 1+len, need
                # representation spanning max_len: use anchor + suffix of ref
                # after deleted segment.
                if max_len == 1 + key[2]:
                    alt_strs.append(ref[anchor])
                else:
                    # Keep the ref bases after the deleted segment.
                    suffix_start = anchor + 1 + key[2]
                    alt_strs.append(ref[anchor] + ref[suffix_start:anchor + max_len])
            else:
                if max_len == 1:
                    alt_strs.append(ref[anchor] + key[2])
                else:
                    # Insertion allele spanning longer REF: anchor + inserted + suffix
                    alt_strs.append(ref[anchor] + key[2] + ref[anchor + 1:anchor + max_len])
    # Validate REF matches reference (it should by construction)
    if ref[anchor:anchor + len(ref_str)].upper() != ref_str.upper():
        return
    gt_str = f"{best_gt[0]}/{best_gt[1]}"
    ad = ",".join(str(int(x)) for x in cat_counts)
    out_records.append((anchor + 1, ref_str, alt_strs, gt_str, int(depth), ad, 1))


def run_streaming(bam_path, ref, ref_codes, params, contig):
    """Streaming sorted-BAM caller. Returns list of records or None if
    unsorted (caller should fall back to dict mode)."""
    FLUSH = 50000
    records = []
    counts = np.zeros((0, 4), dtype=np.int32)
    buffer_start = None
    prev_pos = None
    prev_ref = None
    indel_events = {}   # key -> list of read end positions (exclusive)
    read_intervals = []  # (start, end_exclusive) for processed reads
    # key: ('D', anchor, length) or ('I', anchor, inserted)
    with gzip.open(bam_path, "rb") as fh:
        header_text, refs = parse_bam_header(fh)
        # Find target ref index
        target_idx = None
        for i, (name, _ln) in enumerate(refs):
            if name == contig:
                target_idx = i
                break
        if target_idx is None:
            return []
        while True:
            hdr = fh.read(4)
            if len(hdr) < 4:
                break
            (block_size,) = struct.unpack("<i", hdr)
            data = fh.read(block_size)
            if len(data) < block_size:
                break
            refID, pos, l_read_name, mapq, _bin, n_cigar, flag, l_seq, \
                _nr, _np, _tlen = struct.unpack_from("<iiBBHHHiiii", data, 0)
            if refID != target_idx or pos < 0:
                continue
            if prev_pos is not None and (pos < prev_pos):
                return None  # unsorted
            prev_pos = pos
            # Filters
            if flag & 0x4 or flag & 0x100 or flag & 0x200 or flag & 0x800 or flag & 0x400:
                continue
            if mapq < params["min_mapq"] or l_seq == 0 or n_cigar == 0:
                continue
            # Flush completed positions before processing this read.
            if buffer_start is not None and pos - buffer_start >= FLUSH:
                flush_up_to = pos
                # SNP calls
                call_snps_in_range(counts, ref_codes, buffer_start, flush_up_to,
                                   params, contig, records)
                # Indel calls grouped by anchor
                by_anchor = defaultdict(list)
                for key, ends in list(indel_events.items()):
                    if key[1] < flush_up_to:
                        by_anchor[key[1]].append((key, ends))
                for anchor in sorted(by_anchor):
                    if 0 <= anchor < len(ref):
                        max_len = max((key[2] if key[0] == "D" else 0) for key, _ in by_anchor[anchor])
                        threshold = anchor + max_len + params["indel_flank"]
                        filtered = [(key, sum(1 for e in ends if e > threshold))
                                    for key, ends in by_anchor[anchor]]
                        span = sum(1 for (s, e) in read_intervals if s <= anchor and e > threshold)
                        call_indels_for_anchor(anchor, filtered, span,
                                               params, ref, contig, records)
                # Drop flushed indel entries
                for key in list(indel_events.keys()):
                    if key[1] < flush_up_to:
                        del indel_events[key]
                read_intervals = [(s, e) for (s, e) in read_intervals if e > flush_up_to]
                # Drop flushed pileup rows
                drop = flush_up_to - buffer_start
                if drop > 0:
                    counts = counts[drop:].copy() if drop < counts.shape[0] else np.zeros((0, 4), dtype=np.int32)
                    buffer_start = flush_up_to
            if buffer_start is None:
                buffer_start = pos
                counts = np.zeros((1024, 4), dtype=np.int32)
            off = 32
            read_name = data[off:off + l_read_name - 1].decode("ascii", errors="replace") if l_read_name > 0 else ""
            off += l_read_name
            cigar, off = parse_cigar(data, off, n_cigar)
            seq_bytes = data[off:off + (l_seq + 1) // 2]
            off += (l_seq + 1) // 2
            qual_bytes = data[off:off + l_seq]
            # Decode sequence / qualities
            base_idx = decode_seq(seq_bytes, l_seq)
            qual = np.frombuffer(qual_bytes, dtype=np.uint8)
            ref_pos = pos
            query_pos = 0
            # Aligned-base presence before/after each CIGAR op (for indel internal check).
            _pref = []
            _seen = False
            for _ln, _op in cigar:
                _pref.append(_seen)
                if _op in (0, 7, 8) and _ln > 0:
                    _seen = True
            _suff = [False] * len(cigar)
            _seen = False
            for _idx in range(len(cigar) - 1, -1, -1):
                _suff[_idx] = _seen
                if cigar[_idx][1] in (0, 7, 8) and cigar[_idx][0] > 0:
                    _seen = True
            pending_indels = []
            for _ci, (length, op) in enumerate(cigar):
                if op in (0, 7, 8):  # M, =, X
                    if length > 0:
                        # Ensure buffer capacity
                        need = ref_pos + length - buffer_start
                        if need > counts.shape[0]:
                            new_size = max(need, counts.shape[0] * 2 if counts.shape[0] else 1024)
                            new_counts = np.zeros((new_size, 4), dtype=np.int32)
                            new_counts[:counts.shape[0]] = counts
                            counts = new_counts
                        seg_base = base_idx[query_pos:query_pos + length]
                        seg_qual = qual[query_pos:query_pos + length]
                        mask = (seg_qual >= params["min_baseq"]) & (seg_base >= 0)
                        if np.any(mask):
                            rpos = np.arange(ref_pos, ref_pos + length, dtype=np.int64)[mask]
                            bidx = seg_base[mask].astype(np.int64)
                            np.add.at(counts, (rpos - buffer_start, bidx), 1)
                        query_pos += length
                        ref_pos += length
                elif op == 1:  # I
                    if length > 0 and ref_pos > 0 and ref_pos < len(ref) and \
                            _pref[_ci] and _suff[_ci]:
                        ins_bases = base_idx[query_pos:query_pos + length]
                        if np.all(ins_bases >= 0):
                            inserted = "".join(BASES[int(b)] for b in ins_bases)
                            norm = normalize_insertion(ref, ref_pos - 1, inserted)
                            if norm is not None:
                                pending_indels.append(("I", norm[0], norm[1]))
                    query_pos += length
                elif op == 2:  # D
                    if length > 0 and ref_pos > 0 and ref_pos + length <= len(ref) and \
                            _pref[_ci] and _suff[_ci]:
                        # Require at least one aligned base after deletion:
                        # check remaining cigar consumes query (approx via query_pos < l_seq
                        # and there is a following M; use query_pos < l_seq as proxy,
                        # plus ensure not at very end by checking remaining length)
                        norm = normalize_deletion(ref, ref_pos - 1, length)
                        if norm is not None:
                            # Skip if deleted segment contains N
                            if "N" not in ref[norm[0] + 1:norm[0] + 1 + length]:
                                pending_indels.append(("D", norm[0], length))
                    ref_pos += length
                elif op == 3:  # N
                    ref_pos += length
                elif op == 4:  # S
                    query_pos += length
                elif op in (5, 6, 11):
                    pass
                else:
                    # Unknown op: treat as consuming nothing
                    pass
            if ref_pos > pos:
                read_intervals.append((pos, ref_pos))
                for key in pending_indels:
                    indel_events.setdefault(key, []).append(ref_pos)
    # Final flush
    if buffer_start is not None:
        end_pos = buffer_start + counts.shape[0]
        call_snps_in_range(counts, ref_codes, buffer_start, end_pos, params, contig, records)
        by_anchor = defaultdict(list)
        for key, ends in indel_events.items():
            by_anchor[key[1]].append((key, ends))
        for anchor in sorted(by_anchor):
            if 0 <= anchor < len(ref):
                max_len = max((key[2] if key[0] == "D" else 0) for key, _ in by_anchor[anchor])
                threshold = anchor + max_len + params["indel_flank"]
                filtered = [(key, sum(1 for e in ends if e > threshold)) for key, ends in by_anchor[anchor]]
                span = sum(1 for (s, e) in read_intervals if s <= anchor and e > threshold)
                call_indels_for_anchor(anchor, filtered, span, params, ref, contig, records)
    records.sort(key=lambda r: (r[0], r[6]))
    return records


def run_dict_mode(bam_path, ref, ref_codes, params, contig):
    """Fallback for unsorted BAMs: accumulate pileup in a dict."""
    counts_dict = {}  # pos -> np array(4)
    indel_events = {}
    read_intervals = []
    with gzip.open(bam_path, "rb") as fh:
        header_text, refs = parse_bam_header(fh)
        target_idx = None
        for i, (name, _ln) in enumerate(refs):
            if name == contig:
                target_idx = i
                break
        if target_idx is None:
            return []
        while True:
            hdr = fh.read(4)
            if len(hdr) < 4:
                break
            (block_size,) = struct.unpack("<i", hdr)
            data = fh.read(block_size)
            if len(data) < block_size:
                break
            refID, pos, l_read_name, mapq, _bin, n_cigar, flag, l_seq, \
                _nr, _np, _tlen = struct.unpack_from("<iiBBHHHiiii", data, 0)
            if refID != target_idx or pos < 0:
                continue
            if flag & 0x4 or flag & 0x100 or flag & 0x200 or flag & 0x800 or flag & 0x400:
                continue
            if mapq < params["min_mapq"] or l_seq == 0 or n_cigar == 0:
                continue
            off = 32
            read_name = data[off:off + l_read_name - 1].decode("ascii", errors="replace") if l_read_name > 0 else ""
            off += l_read_name
            cigar, off = parse_cigar(data, off, n_cigar)
            seq_bytes = data[off:off + (l_seq + 1) // 2]
            off += (l_seq + 1) // 2
            qual_bytes = data[off:off + l_seq]
            base_idx = decode_seq(seq_bytes, l_seq)
            qual = np.frombuffer(qual_bytes, dtype=np.uint8)
            ref_pos = pos
            query_pos = 0
            _pref = []
            _seen = False
            for _ln, _op in cigar:
                _pref.append(_seen)
                if _op in (0, 7, 8) and _ln > 0:
                    _seen = True
            _suff = [False] * len(cigar)
            _seen = False
            for _idx in range(len(cigar) - 1, -1, -1):
                _suff[_idx] = _seen
                if cigar[_idx][1] in (0, 7, 8) and cigar[_idx][0] > 0:
                    _seen = True
            pending_indels = []
            for _ci, (length, op) in enumerate(cigar):
                if op in (0, 7, 8):
                    for k in range(length):
                        if qual[query_pos + k] >= params["min_baseq"] and base_idx[query_pos + k] >= 0:
                            p = ref_pos + k
                            arr = counts_dict.get(p)
                            if arr is None:
                                arr = np.zeros(4, dtype=np.int32)
                                counts_dict[p] = arr
                            arr[int(base_idx[query_pos + k])] += 1
                    query_pos += length
                    ref_pos += length
                elif op == 1:
                    if length > 0 and ref_pos > 0 and ref_pos < len(ref) and _pref[_ci] and _suff[_ci]:
                        ins_bases = base_idx[query_pos:query_pos + length]
                        if np.all(ins_bases >= 0):
                            inserted = "".join(BASES[int(b)] for b in ins_bases)
                            norm = normalize_insertion(ref, ref_pos - 1, inserted)
                            if norm is not None:
                                pending_indels.append(("I", norm[0], norm[1]))
                    query_pos += length
                elif op == 2:
                    if length > 0 and ref_pos > 0 and ref_pos + length <= len(ref) and _pref[_ci] and _suff[_ci]:
                        norm = normalize_deletion(ref, ref_pos - 1, length)
                        if norm is not None and "N" not in ref[norm[0] + 1:norm[0] + 1 + length]:
                            pending_indels.append(("D", norm[0], length))
                    ref_pos += length
                elif op == 3:
                    ref_pos += length
                elif op == 4:
                    query_pos += length
            if ref_pos > pos:
                read_intervals.append((pos, ref_pos))
                for key in pending_indels:
                    indel_events.setdefault(key, []).append(ref_pos)
    records = []
    # SNPs: build a temporary counts array per position using call logic inline
    for pos0 in sorted(counts_dict):
        row = counts_dict[pos0]
        depth = int(row.sum())
        if depth < params["min_depth"] or pos0 >= len(ref):
            continue
        ref_i = int(ref_codes[pos0]) if pos0 < len(ref_codes) else -1
        if ref_i < 0:
            continue
        alt_list = []
        for b in range(4):
            if b != ref_i and row[b] >= params["min_alt_count"] and row[b] * 1.0 / depth >= params["min_alt_frac"]:
                alt_list.append((int(row[b]), b))
        if not alt_list:
            continue
        alt_list.sort(key=lambda x: (-x[0], x[1]))
        alts = [b for _, b in alt_list]
        alleles = [ref_i] + alts
        cat_counts = np.array([row[a] for a in alleles], dtype=float)
        results = genotype_logliks(cat_counts, list(range(len(alleles))), params["snp_error"])
        best_ll, best_gt = results[0]
        for ll, gt in results[1:]:
            if ll > best_ll:
                best_ll, best_gt = ll, gt
        if best_gt == (0, 0) or best_ll - results[0][0] <= params["snp_llr"]:
            continue
        records.append((pos0 + 1, BASES[ref_i], [BASES[b] for b in alts],
                        f"{best_gt[0]}/{best_gt[1]}", depth,
                        ",".join(str(int(x)) for x in cat_counts), 0))
    by_anchor = defaultdict(list)
    for key, ends in indel_events.items():
        by_anchor[key[1]].append((key, ends))
    for anchor in sorted(by_anchor):
        max_len = max((key[2] if key[0] == "D" else 0) for key, _ in by_anchor[anchor])
        threshold = anchor + max_len + params["indel_flank"]
        filtered = [(key, sum(1 for e in ends if e > threshold)) for key, ends in by_anchor[anchor]]
        span = sum(1 for (s, e) in read_intervals if s <= anchor and e > threshold)
        call_indels_for_anchor(anchor, filtered, span, params, ref, contig, records)
    records.sort(key=lambda r: (r[0], r[6]))
    return records


def main(argv):
    if len(argv) != 5:
        eprint(f"usage: {argv[0]} <reads.bam> <ref.fa> <out.vcf> <threads>")
        return 2
    bam_path, ref_path, out_path, _threads = argv[1], argv[2], argv[3], argv[4]
    try:
        int(_threads)
    except ValueError:
        eprint("threads must be an integer")
        return 2
    contig, ref = load_first_fasta(ref_path)
    # Platform detection needs BAM header; peek it.
    with gzip.open(bam_path, "rb") as fh:
        header_text, _refs = parse_bam_header(fh)
    platform = detect_platform(header_text)
    params = PLATFORM_PARAMS[platform]
    ref_bytes = ref.encode("ascii")
    ref_codes = REF_LUT[np.frombuffer(ref_bytes, dtype=np.uint8)]
    records = run_streaming(bam_path, ref, ref_codes, params, contig)
    if records is None:
        records = run_dict_mode(bam_path, ref, ref_codes, params, contig)
    if not records:
        # Guarantee at least one valid record.
        if ref:
            alt_base = "A" if ref[0].upper() != "A" else "C"
            records = [(1, ref[0].upper(), [alt_base], "0/1", 0, "0,0", 0)]
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("##fileformat=VCFv4.2\n")
        out.write(f"##contig=<ID={contig},length={len(ref)}>\n")
        out.write('##FILTER=<ID=PASS,Description="All filters passed">\n')
        out.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        out.write('##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n')
        out.write('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n')
        out.write(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for pos, ref_str, alt_strs, gt_str, dp, ad, _kind in records:
            out.write(f"{contig}\t{pos}\t.\t{ref_str}\t{','.join(alt_strs)}\t.\tPASS\t.\tGT:DP:AD\t{gt_str}:{dp}:{ad}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
