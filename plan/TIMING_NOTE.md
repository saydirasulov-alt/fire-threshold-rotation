# Note on the timing of amendments (11 December 2026)

`PREREG_R1.md` is kept unchanged so that its SHA-256 digest in `SHA256SUMS` remains valid.
The plan was kept as a file in the project and was not deposited with a third-party registry.
A check of the stated amendment times against the modification times of the output files found
the following discrepancies.

1. Amendment 2 is headed "before any R1 evaluation dump was made" (stated time 4 December, 19:30 KST).
   The evaluation log shows prediction dumps for the primary detector being written from 19:17 on that
   day. The first file with contrasts between arms was written at 19:49. The amendment therefore
   preceded the first result but not the first dump.
2. Amendment 6 is headed "before any frame-level number was computed" (stated time 9 December,
   19:45 KST). The frame-level output file has a modification time of 19:44. The frame-level analysis
   is treated as exploratory in the article.
3. Amendments 7 and 8 were first given times later than the time at which the file was saved. The plan
   itself records this correction.
4. Diagnostic B of Amendment 9 was mis-specified, as the addendum in the plan records.

Amendments 5, 7, 8 and 10 concern analyses that are not reported in the article (see the
Supplementary Material, Section S2).
