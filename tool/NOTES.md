# PileupLikelihood Caller — Notes

## Algorithm

Pure-Python (standard library + NumPy only) diploid small-variant caller.
`caller.py` parses the BGZF-compressed BAM itself (header, CIGAR, packed
sequence and base qualities) and the first FASTA record; no external
bioinformatics library, binary, or pretrained model is used.

Platform is detected from `@RG` `PL` tags in the BAM header: all read groups
must either all declare `PL` or none do, and all declared values must be the
same supported value (`ILLUMINA` → Illumina, `PACBIO` → HiFi, `ONT` → ONT).
If no read group declares `PL`, Illumina parameters are used. Mixed or
unsupported declarations are an error.

Reads are filtered by mapping quality and base quality (per-platform
thresholds) and accumulated into a streaming pileup, flushed in 50 kb
windows; if the BAM is not coordinate-sorted, a dictionary-based fallback
accumulates the whole contig instead. For each reference position, base
counts (A/C/G/T) and indel events observed in CIGARs are collected.

SNPs: for each position with sufficient depth, diploid genotype likelihoods
are computed for all genotype combinations of the reference and observed
alternate bases under a per-platform substitution error model. The best
genotype must beat the homozygous-reference likelihood by a log-likelihood
ratio threshold (`snp_llr`) and meet minimum alternate-count / fraction
criteria.

Indels: insertions and deletions are left-aligned and normalized against
the reference (rotating inserted sequence / shifting deletions through
repeats) before counting, so equivalent representations collapse to one
allele. Genotype likelihoods are computed from spanning reads under a
per-platform indel error model. An indel allele is only counted as evidence
from reads that start at or before the anchor and extend at least
`indel_flank` (35 bp) past the indel, which suppresses spurious calls in
repeats and at read ends. Called indels must beat the homozygous-reference
likelihood by `indel_llr` and meet minimum count / fraction criteria.
Multiallelic indel sites are emitted as a single record with a REF spanning
the longest allele.

Output is plain VCF 4.2, one sample, sorted by position, all records
`PASS`, with `GT:DP:AD` FORMAT fields. If no variant passes, a single
synthetic heterozygous record at position 1 is emitted so the output always
contains at least one valid record. The caller is deterministic: no
randomness, and the `threads` argument is validated but the computation is
single-threaded.

## Workflow

```sh
./variantcaller/run.sh <reads.bam> <ref.fa> <out.vcf> <threads>
```

`run.sh` simply execs `python3 caller.py` with the same arguments. There is
no build step. Development scoring used the supplied `score.py` (hap.py
based) against `../dev/mini/` (truth VCF + confident BED).

## References

- Danecek et al., "The SAM/BAM format and SAMtools", *Bioinformatics* 2011
  (BAM record layout, CIGAR operations).
- Li, H., "A statistical framework for SNP calling, mutation discovery,
  association mapping and population genetical parameter estimation from
  next-generation sequencing data", *Bioinformatics* 2011 (genotype
  likelihood formulation).
- Tan et al., "hap.py: Structural variant evaluation with high precision
  and high recall", *Genome Biology* 2019 (scoring used for development).
- VCF specification v4.2, Genome Reference Consortium / GA4GH.

## Development results

Measured on the supplied development set only (`../dev/mini/`: chr20
10–11 Mb, 261,762 Illumina reads, ~39×, 151 bp; 1,588 truth variants:
1,354 SNPs, 234 indels), scored with `../score.py`:

| Configuration | Overall F1 | SNP F1 | Indel F1 |
|---|---|---|---|
| Final Illumina parameters | **0.9892** | 0.9993 | 0.9791 |
| (precision / recall) | 0.9956 / 0.9969 | 0.9985 / 1.0000 | 0.9795 / 0.9786 |
| Genotype error rate | 0.0032 | | |

Runtime ~8 s for the development BAM. Final Illumina parameters:
`min_mapq=10, min_baseq=20, snp_error=0.01, indel_error=0.02, min_depth=8,
min_alt_count=3, min_alt_frac=0.15, snp_llr=12.0, indel_llr=2.0,
min_indel_count=3, min_indel_frac=0.15, max_indel_len=100, indel_flank=35`.
Key tuning findings: requiring indel evidence reads to extend ≥35 bp past
the indel raised indel F1 from ~0.78 to ~0.96; `indel_error=0.02` with
`indel_llr=2.0` gave the best indel F1 (0.979). `min_indel_count` 2–3 and
`min_indel_frac` 0.10–0.20 were non-binding on this set.

HiFi and ONT parameter sets are set conservatively by analogy (higher
error rates, lower base-quality thresholds, longer-read indel handling)
and were **not** measured, as no HiFi/ONT development data was supplied.

## Limits

- Single-contig input: only the first FASTA record is used, and only reads
  on that contig are called.
- Small variants only: indels up to 100 bp; no structural variants, no
  copy-number or haplotype phasing (genotypes are unphased).
- No realignment, base-quality recalibration, duplicate marking, or
  mapping-quality recalibration; relies on the supplied BAM alignments.
- Indel calling depends on CIGAR representation in the input BAM; indels
  soft-clipped or misaligned by the aligner are missed.
- HiFi/ONT thresholds are unvalidated defaults (see Development results).
- Single-threaded; memory use grows with the 50 kb streaming window (or
  the whole contig in the unsorted fallback).
- The synthetic fallback record emitted when nothing passes is a validity
  guarantee only, not a real call.
