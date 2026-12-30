# BloodVector native desktop prototype

Exact integer vector search. Uses the CLI kernel with a parity-checked source snapshot. Edit the supplied JSON, invoke the action, inspect results or clear. This is an exploratory UI, not a full production app, and its action benchmark does not measure GPU rendering.

```sh
cd desktop
blood pkg lock
blood check
blood lint
blood test
blood test --engine native
blood build vector_desktop.main -o desktop-app
blood bench
./desktop-app
```

Native host prerequisites: https://github.com/anomalyco/blood/tree/v0.0.26/pkg/ui.
