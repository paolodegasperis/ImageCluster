# Contributing to ImageCluster

## Report a bug or suggest a change

Search the [existing issues](https://github.com/paolodegasperis/ImageCluster/issues) before opening a new one. For a bug, include the ImageCluster version, operating system, steps to reproduce, and what you expected to happen. For model-related issues, include the model name and whether you used CPU or GPU. Remove tokens, personal paths, and private collection data from logs and screenshots.

For a substantial change, open an issue first to describe the problem and discuss the approach.

## Set up the development environment

Fork [ImageCluster](https://github.com/paolodegasperis/ImageCluster), clone your fork, and create a branch from `main`. Follow the [manual setup instructions](README.md#manual-setup-technical-users) to create a virtual environment and install PyTorch for your platform. Activate the environment and run these commands from the repository root.

```bash
python -m pip install -r requirements-dev.txt
python run.py
```

See the [technical overview](docs/TECHNICAL_OVERVIEW.md) for the application layout.

## Check your changes

Run the Python tests and lint checks from the repository root.

```bash
python -m pytest
python -m ruff check .
```

For changes to JavaScript download or export helpers, run the JavaScript tests with Node.js.

```bash
node --test tests/js/download_helpers.test.js
```

For changes to the interface, check the affected page in the running app and note what you tested.

## Open a pull request

Push your branch to your fork and open a pull request targeting `main` in the ImageCluster repository. Describe the problem, summarize the change, and list the checks you ran. Link the related issue and include screenshots if they help reviewers understand a visual change.

Keep the pull request focused. Update the relevant documentation when behavior or setup changes. Keep local settings, credentials, downloaded model weights, and private images out of commits.
