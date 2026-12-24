#!/usr/bin/env bash
# May this checkout be published to real PyPI? release-pypi.yml runs it first.
#
# Yes only when HEAD is the commit tagged v<version of pyproject.toml> and is on
# master. Anyone who can push a tag could otherwise publish a commit nobody
# reviewed, and a tag that does not match the version would publish the version of
# another release. A dispatch is held to the same rule: run it on the tag.
#
# Needs the tags and origin/master (actions/checkout with fetch-depth: 0).
set -euo pipefail

version=$(sed -nE 's/^version = "([^"]+)".*/\1/p' pyproject.toml | head -n 1)
[ -n "$version" ] || { echo "::error::no version in pyproject.toml"; exit 1; }
tag="v$version"
head=$(git rev-parse HEAD)

if [ "${GITHUB_REF_TYPE:-}" = tag ] && [ "${GITHUB_REF_NAME:-}" != "$tag" ]; then
    echo "::error::tag $GITHUB_REF_NAME does not match the version in pyproject.toml ($version)"
    exit 1
fi
if [ "$(git rev-parse -q --verify "refs/tags/$tag^{commit}" || true)" != "$head" ]; then
    echo "::error::$head is not the commit tagged $tag; run this workflow on that tag"
    exit 1
fi
if ! git merge-base --is-ancestor "$head" refs/remotes/origin/master; then
    echo "::error::$tag ($head) is not on master"
    exit 1
fi
echo "OK: $tag is $head, on master"
