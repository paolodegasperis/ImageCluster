# ImageCluster 7.0.1 · Explore & Compare

ImageCluster is a local research tool for exploring image collections and comparing what different embedding models retrieve. It is designed for art historians, museum teams, researchers and anyone working with visual collections.

| Workflow | What you can do |
| --- | --- |
| **Explore** | Project one model's image embeddings into a 2D map, group images into clusters, search by text or example images, and inspect similarity and nearest-neighbor graphs. |
| **Compare** | Run the same retrieval trial across several models, inspect their rankings side by side, and save the trial conditions, results and your assessment. |

Image processing and model inference run on your computer. The initial setup downloads Python packages and model checkpoints. The web interface runs on loopback by default.

## Quick start

1. Download and extract the [GitHub release archive](https://github.com/paolodegasperis/ImageCluster/releases). Keep the launchers and their supporting folders together.
2. On **Windows**, run `Start Windows.bat`. Choose CPU for the simplest setup or CUDA for a compatible NVIDIA GPU and driver. On **macOS**, open Terminal in the extracted directory and run `bash "./Start macOS.command"`.
3. Open the [local dashboard](http://127.0.0.1:8765/) if your browser does not open automatically.
4. Put a small set of images in `img/` for Explore, or choose an existing local folder in Compare.

Allow time and disk space for the initial environment setup and the first load of each checkpoint. Installation details and CPU/GPU variants are documented in the [bootstrap guide](bootstrap/README.md).

On Windows, the launcher selects a stable Python 3.10 through 3.14 for the packaged PyTorch setup. If no compatible interpreter is found, the installer offers Python 3.12. To retry after extracting a previous candidate that used Python 3.15, start from a newly extracted folder or rename the old `.venv` before restarting.

## Explore one model

1. Open **Explore**, scan the `img/` folder and choose a model.
2. Choose a projection method such as UMAP, t-SNE or MDS. Enable clustering if you want to inspect groups.
3. Generate the projection and browse the map, mosaic or cluster gallery. Depending on the model, search by text or use one or more images as examples.
4. Open a saved projection in **Neighbor graph**, **Lenses** or **Compare two images** to inspect connections, test conceptual contrasts or study an individual pair. Export projections, image sets or contact sheets where the view supports them.

The [in-app feature guide](http://127.0.0.1:8765/guide) explains how to interpret each view. [Italian edition](http://127.0.0.1:8765/guide/it).

## Compare retrieval across models

### Prepare a session

1. Open **Compare** and choose **New session**. Enter a session name, choose a local image folder and use **Scan folder** to check the image count.
2. Choose at least two models. Their cards show supported retrieval tasks, software requirements and checkpoint details.
3. Select **Create session and prepare**. Compare prepares the embedding indexes sequentially and reuses a compatible cached index when available. Model status cards show progress and errors. The corpus manifest and preparation records document exclusions, checkpoint information and timing.

### Run and inspect a trial

| Choice | Meaning |
| --- | --- |
| **Text-to-Image (T2I)** | Rank images against a written description. Only models that support text retrieval enter the ranking. |
| **Image-to-Image (I2I)** | Rank images against a corpus image or an external image. The query image and byte-identical copies are excluded from the candidates when present. |
| **Relevance criterion** | Record what you consider a useful match before you study the rankings. The criterion is saved as research context. |
| **Top-K** | Request a maximum number of results per model. The number of eligible candidates determines the effective K. |

For a T2I trial, you might enter *a woman in a forest with a dog* and record that all three elements must be visible. After running the trial, use the model tabs to inspect the ranked thumbnails, filenames, original positions and scores. The filter only changes which recorded results are shown. Select a thumbnail for a larger preview.

The summary reports the original query, the number of **candidate images (N)** and the **results per model (K)**. If two models both rank 10 images out of 165 candidates, N is 165 and the effective K is 10. **Candidate corpus** lists the images eligible for that trial and explains exclusions. The shared set is built from images valid for the participating models that could process the query.

**Text input** shows how each text-capable model received the query. A model may use a documented native prefix. Compare records the effective input, tokenizer settings and whether truncation was detected when that information is available. Model tabs distinguish completed searches, unsupported tasks, processing errors and models that were skipped for the trial.

### Read the comparison and record your assessment

Select **Compare rankings** to see two completed results side by side. Cross-ranks show where a shared image appears in the other list. Each model ranks the shared candidates by cosine similarity in its own embedding space. Interpret similarity scores within each model's ranking.

- **Shared images** counts the images in both result lists.
- **Top-K overlap** divides that count by the effective K.
- **Jaccard index** divides that count by the number of distinct images across both lists. With four shared images in two lists of ten, the overlap is 40% and Jaccard is 0.25.

The overlap measures describe agreement in *selection*. Use cross-ranks to inspect ordering and your relevance criterion to assess the images. When K exceeds half of N, some overlap is inevitable. When K equals N, both lists include the full pool and the overlap metrics lose their usefulness for distinguishing selections.

You can save an optional **utility rating** from 1 to 5, notes for an individual model and observations about a model pair. Record overall conclusions under **Document the session**.

### Continue or export a session

Use **Saved session → Open** to return to the recorded trials. **Prepare or add models** adds indexes for future trials. **Use this trial’s configuration** loads the recorded inputs into the form so you can run a separate trial. Earlier rankings and conditions remain available for review.

- **Download HTML** creates a self-contained, printable report. Choose no thumbnails, reduced thumbnails or standard thumbnails depending on what can be shared.
- **Download JSON** exports structured trial data, rankings, metrics and research notes. Image files are excluded from the JSON export.

Reproducing a trial requires the source images and the recorded checkpoint and software configuration. The exported report documents the experiment. Keep the underlying image collection separately.

## Choose a model

OpenCLIP ViT-B/32 and SigLIP Base are practical starting points for text and image retrieval. DINOv2 Base provides an image-only comparison. For multilingual queries, consult the locally available multilingual models and use a representative sample of the actual collection.

Open **Model cards** from the app to check model descriptions and hardware guidance. Some checkpoints require accepting their access terms and entering a Hugging Face token in **Info and settings**. The first compatible launch can download the weights. Additional model installers are listed in the [bootstrap guide](bootstrap/README.md).

## Available embedding models

| Model | Text search | Hardware |
|---|:---:|---|
| OpenCLIP · ViT-B-32 · LAION-2B | ✓ | CPU / GPU |
| CLIP · OpenAI ViT-B/32 | ✓ | CPU / GPU |
| SigLIP · Base patch16 224 | ✓ | CPU / GPU |
| SigLIP 2 · Base patch16 224 | ✓ | GPU recommended |
| Visual Features · OpenCV | — | CPU / GPU |
| MobileCLIP · B · OpenCLIP checkpoint | ✓ | CPU / GPU |
| DINOv2 · Base | — | CPU / GPU |
| Nomic Embed Vision · v1.5 *(unavailable)* | — | GPU recommended |
| ImageBind · Huge *(optional)* | — | Large GPU |
| MetaCLIP · ViT-B/32 *(NC)* | ✓ | CPU / GPU |
| MetaCLIP · ViT-L/14 *(NC)* | ✓ | GPU recommended |
| MetaCLIP 2 · Worldwide H/14 *(NC)* | ✓ | Large GPU |
| MetaCLIP 2 · Worldwide B/32 *(NC)* | ✓ | GPU recommended |
| MobileCLIP2 · S2 | ✓ | CPU / GPU |
| MobileCLIP2 · B | ✓ | CPU / GPU |
| MobileCLIP2 · S4 | ✓ | GPU recommended |
| HQ-CLIP · B/16 | ✓ | CPU / GPU |
| EmbeddingGemma 2 *(optional)* | ✓ | GPU recommended |
| Clipstral *(optional)* | ✓ | GPU recommended |
| CultureCLIP · B/32 *(NC)* | ✓ | CPU / GPU |
| PE-Core · B/16 | ✓ | CPU / GPU |
| EVA-CLIP · L/14 | ✓ | GPU recommended |
| EVA-CLIP · bigE/14 | ✓ | Large GPU |
| Qwen3-VL Embedding · 2B *(optional)* | ✓ | Large GPU |
| Qwen3-VL Embedding · 8B *(optional)* | ✓ | BF16-capable CUDA GPU, 16 GiB free VRAM required, 24 GiB total recommended |
| Jina v5 Omni · Small *(optional, NC)* | ✓ | GPU recommended |

Models marked *optional* use a separate installer. *NC* indicates a non-commercial checkpoint licence. *Unavailable* indicates a model listed for reference, with the reason shown in its model card. Hardware guidance is approximate. Check each model card for software, memory and licence requirements.

## Local data and licences

- `img/` is the default image folder.
- `output/` contains Explore indexes, projections and exports, plus local settings.
- `.compare/` contains saved Compare sessions, image indexes, thumbnails and external query images. Keep this folder if you want to move or back up your research.

ImageCluster is distributed under the [MIT licence](LICENSE). Model checkpoints and bundled assets carry their own terms. See the model cards and the [IBM Plex Sans licence](app/fonts/OFL-IBM-Plex-Sans.txt).

## Documentation and citation

- [Compare user guide in Italian](docs/README_COMPARE.md)
- [Technical architecture and comparison protocol](README_TECH_STACK.md)
- [Installation and optional model packages](bootstrap/README.md)
- [Changelog](CHANGELOG.md)

For scholarly work, cite the ImageCluster release you used and record the model checkpoint, query and experiment settings. Cite [ImageCluster 7.0.0](https://doi.org/10.5281/zenodo.24892410) when citing that version. Zenodo also provides a [DOI for all versions](https://doi.org/10.5281/zenodo.20344849). The [previous reference for v5.5](https://doi.org/10.5281/zenodo.20691432) remains valid for that version.
