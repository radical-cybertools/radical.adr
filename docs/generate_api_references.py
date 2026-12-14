"""Generate the API reference pages and navigation for radical.adr (mkdocstrings).

Mirrors radical.asyncflow/docs/generate_api_references.py, adapted to radical.adr:
skips __init__/__main__, private modules (``_*``), and the deprecation stubs under tools/.
"""

from pathlib import Path

import mkdocs_gen_files

nav = mkdocs_gen_files.Nav()

src = Path(__file__).parent.parent / "src"
package_dir = src / "radical" / "adr"

# Internal modules not worth a public API page.
SKIP = {
    ("radical", "adr", "_compat"),
    ("radical", "adr", "tools", "asyncflow_tools"),
    ("radical", "adr", "tools", "registry"),
}

for path in sorted(package_dir.rglob("*.py")):
    module_path = path.relative_to(src).with_suffix("")
    doc_path = path.relative_to(src).with_suffix(".md")
    full_doc_path = Path("api", doc_path)

    parts = tuple(module_path.parts)

    if parts[-1] == "__init__":
        parts = parts[:-1]
        doc_path = doc_path.with_name("index.md")
        full_doc_path = full_doc_path.with_name("index.md")
    elif parts[-1] == "__main__":
        continue
    elif parts[-1].startswith("_") or parts in SKIP:
        continue

    nav[parts] = doc_path.as_posix()

    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        ident = ".".join(parts)
        fd.write(f"# {ident}\n\n::: {ident}")

    mkdocs_gen_files.set_edit_path(full_doc_path, path)

with mkdocs_gen_files.open("api/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
