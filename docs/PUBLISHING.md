# Publishing ImageCluster 7

The release target is [paolodegasperis/ImageCluster](https://github.com/paolodegasperis/ImageCluster). The release tag is `v7.0.0`.

## Review the release branch

1. Review the working tree and the diff against the target branch. Include only changes approved for the release. In particular, review local changes that were already present when work on Compare began.
2. Confirm that `backend/version.py`, the README and the changelog identify version 7.0.0. Review the citation against the Zenodo release record before making the version-specific DOI public.
3. Stage the reviewed paths explicitly. Check `git diff --cached --name-status` and `git diff --cached --check` before committing.

## Inspect the release archive

Build the archive from a reviewed Git tree or tag. A ZIP of the development folder can include local data even when Git ignores it.

```powershell
git archive --format=zip --prefix=ImageCluster-7.0.0/ --output=ImageCluster-7.0.0.zip v7.0.0
```

Open the ZIP and review its contents before uploading. It should include the entry points, bootstrap scripts, application, dependencies, README, changelog, licences and the bundled font. The only expected files under `img/` and `output/` are tracked `.gitkeep` placeholders.

Check that the archive has no `.compare/`, user images, embeddings, projections, exports, logs, local token settings, virtual environments, caches or Git metadata. In particular, inspect the archive itself for `output/local_settings.json` and credentials.

Extract the exact archive into an empty directory and check the first launch, both modes, saved Compare sessions and exports. Verify the Windows launcher from the extracted archive because Git archives store the committed contents, while `.gitattributes` controls checkout line endings. On macOS, use `bash "./Start macOS.command"` as documented in the README and verify inference on the supported device.

## Publish and archive

After approval, use the reviewed release commit for the annotated `v7.0.0` tag and GitHub release. The GitHub archive, any uploaded ZIP and the Zenodo record should identify the same release contents.

Check how the existing Zenodo record was created before choosing the archive route. If it is linked to GitHub release archiving, check the Zenodo ingestion result. For a manually managed record, create a new version of that record. Add the DOI assigned to version 7.0.0 to the GitHub citation information once verified.

- [Zenodo GitHub integration](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/)
- [Zenodo record versions](https://help.zenodo.org/docs/deposit/manage-versions/)
