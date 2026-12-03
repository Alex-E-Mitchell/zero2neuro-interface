"""Turn a pytest XML report into a Markdown summary."""

import argparse
from html import escape
from xml.etree import ElementTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("title")
    args = parser.parse_args()

    print(f"### {args.title}\n")

    try:
        report = ElementTree.parse(args.report)
    except (OSError, ElementTree.ParseError):
        print("Could not read the pytest report. See the test step logs.")
        return

    results = {"Passed": [], "Failed": [], "Errors": [], "Skipped": []}
    for test in report.iter("testcase"):
        name = test.get("name", "Unnamed test")
        module = test.get("classname")
        full_name = f"{module}.{name}" if module else name

        if test.find("error") is not None:
            results["Errors"].append(full_name)
        elif test.find("failure") is not None:
            results["Failed"].append(full_name)
        elif test.find("skipped") is not None:
            results["Skipped"].append(full_name)
        else:
            results["Passed"].append(full_name)

    print(" · ".join(f"**{label}** {len(names)}" for label, names in results.items()))

    for label in ("Failed", "Errors", "Skipped", "Passed"):
        names = results[label]
        if not names:
            continue

        collapsible = label in ("Skipped", "Passed")
        if collapsible:
            print(f"\n<details>\n<summary>{label} tests ({len(names)})</summary>\n")
        else:
            print(f"\n#### {label}\n")

        for name in names:
            print(f"- <code>{escape(name)}</code>")

        if collapsible:
            print("\n</details>")


if __name__ == "__main__":
    main()