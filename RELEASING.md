# Preparing a release

`CHANGELOG.md` is the curated record. Release preparation reads it from an existing
tag, creates a **draft**, and never changes the repository. The existing publication
workflow uploads to PyPI only after a maintainer publishes the GitHub Release.

## Before tagging

1. Review `Unreleased`, including breaking changes and migration instructions.
   Pick the version and release date, and ensure package version metadata agrees.
2. Move the entries to `## [VERSION] - YYYY-MM-DD`, without the tag's leading `v`.
   Restore an empty `## [Unreleased]` above it. Use the Keep a Changelog categories;
   migration subheadings belong below the relevant category, at level four or deeper.
3. Set comparison links for the chosen tag names. For example:

   ```markdown
   [Unreleased]: https://github.com/OWNER/REPO/compare/v1.2.3...HEAD
   [1.2.3]: https://github.com/OWNER/REPO/compare/v1.2.2...v1.2.3
   ```

   Commit and merge this change before creating and pushing the tag. The new
   comparison URL starts working once the tag exists on GitHub, before publication.
   Earlier notes can remain on the linked GitHub Releases page; do not infer history.
4. Check extraction locally, using the same version:

   ```sh
   python tools/release-utils/extract_release_notes.py CHANGELOG.md v1.2.3 /tmp/deepfabric-release-notes.md
   ```

   Inspect the output, particularly migration commands and reference links. Use
   absolute documentation links. The extractor preserves reference definitions
   but does not resolve relative URLs, check remote links, or judge note completeness.

## Prepare and publish

After pushing the tag, open **Actions → Prepare draft release → Run workflow**.
Choose the branch containing the intended release tooling and enter the exact
existing tag. The workflow must exist on the repository's default branch for
manual dispatch. The tooling comes from the selected branch; `CHANGELOG.md` comes
from the separate `refs/tags/TAG` checkout. A branch with the same name cannot
substitute for a missing tag. No project dependency installation is required.

The extractor is the policy boundary:

| Result | Preparation behavior |
| --- | --- |
| `available` | Create a draft with the validated section body. |
| `missing` | Warn and create a draft with GitHub-generated notes. |
| `invalid` | Fail without creating a release; correct the intended notes. |

Its CLI prints a JSON status/reason and exits 0, 3, or 2 respectively. Output is
removed before extraction and written only on success. Missing files and absent
requested versions qualify for fallback. A populated `Unreleased` is reported
explicitly and never used as a substitute. Duplicate/malformed requested sections,
invalid dates, unclosed fences obscuring the requested version, unreadable input,
and empty sections fail. Headings, comments, and reference definitions alone do
not make a section nonempty. Category names and comparison links are not validated.

Supported tags are three numeric components with an optional leading `v`, optional
prerelease suffix (`-rc.1` or `rc1`), and optional `+build` metadata; maximum length
is 128 characters. This is input validation, not a Semantic Versioning policy.
Headings use ATX `#` syntax; fences use backticks or tildes. Setext headings,
blockquoted release headings, and general Markdown extensions are outside this
repository format. Keep version headings at level two.

Check the job summary for the draft URL, note source, and fallback reason. Review
breaking changes and migration details even when preparation succeeded. Existing
releases are reported without replacing notes. Runs for the same tag are serialized.
Authentication, missing-tag checkout, unexpected extractor, and GitHub API failures
remain failures. If draft creation succeeds but its subsequent verification fails,
inspect the draft before retrying: it may already exist. Preparation never publishes.

Publish the reviewed draft manually in GitHub. The existing `release: published`
workflow builds the release event's tag and uploads to PyPI. Publishing with an
Actions `GITHUB_TOKEN` generally does not trigger another workflow.

## Backfill a published release

When curated notes were missing at tagging, backfill the **final published release
body**, including reviewed "What's Changed" content. This is an explicit local
operation after release review, separate from preparation:

```sh
# Preview; reads GitHub but does not modify the changelog.
python tools/release-utils/backfill_release_notes.py v1.2.3 --repo OWNER/REPO

# Fetch again and apply locally; review the displayed diff before committing.
python tools/release-utils/backfill_release_notes.py v1.2.3 --repo OWNER/REPO --write
```

Requires authenticated GitHub CLI (`gh`) with read access. Always supply the intended
repository, especially on a fork. Optional `--changelog PATH` selects another file.
The script never invokes Git, commits, pushes, tags, or creates a PR. Preview is not
a frozen snapshot: `--write` reads the release again, so inspect its displayed diff.

The script uses the release's UTC publication date and normalized tag, nests ATX
headings such as `## What's Changed` below the version heading, and leaves fenced
commands intact. It inserts by release date, preserves `Unreleased` entries and
existing version sections, and refuses an already-present requested version,
ambiguous ordering, or unclosed fences. A missing file starts with an empty
`Unreleased`. Missing version link definitions point to the release page; existing
comparison definitions are retained. Adjust comparisons during review when prior
tag names are known. No automatic category classification or rewriting of prose
is performed; review the body against the changelog conventions.

Review and commit the result on the appropriate branch through a separate PR.
Reconcile any overlapping `Unreleased` entries manually. The published tag stays
unchanged. To include notes in the tagged changelog itself, review and commit them
before tagging instead of using post-release backfill.
