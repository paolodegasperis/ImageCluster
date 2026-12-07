# Changelog

## v7.0.1 - Shepard rank correlation

- Compute Spearman correlation with average ranks for tied distances in Shepard diagrams. A constant distance series now yields an undefined correlation.
- Add regression coverage for ties, constant distances, pair order and JSON output. SciPy remains optional.

## v7.0.0 - Explore & Compare

- The dashboard offers Explore for one-model workflows and Compare for multi-model evaluation.
- Compare prepares local image indexes sequentially and reuses matching embeddings. Run T2I and I2I trials on a shared candidate corpus with cosine ranking, recorded text treatment, timing and model-specific status.
- Inspect side-by-side results and pairwise Top-K overlap and Jaccard, with explicit notices when K saturates the corpus.
- Save, reopen and extend research sessions, including ratings, annotations, conclusions and external query images. Export versioned JSON or an offline printable HTML report with optional thumbnails.
- Includes IBM Plex Sans, contextual method help, preparation progress and trial feedback.

## Earlier releases

See the [GitHub release history](https://github.com/paolodegasperis/ImageCluster/releases).
