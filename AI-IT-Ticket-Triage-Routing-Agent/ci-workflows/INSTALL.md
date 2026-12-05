# Installing the CI workflow files

These two files could not be written directly into `.github/workflows/` by the
remote file bridge — GitHub Actions workflow files can execute code, so the
bridge refuses to write them. That's a sensible guard, not a bug.

They're staged here as `.txt` instead. Move them into place yourself:

```bash
cd ~/"it-triage-agent copy"
mkdir -p .github/workflows
mv ci-workflows/eval.yml.txt      .github/workflows/eval.yml
mv ci-workflows/eval-full.yml.txt .github/workflows/eval-full.yml
rmdir ci-workflows 2>/dev/null || rm -rf ci-workflows
```

Verify they parse as valid YAML before trusting them:

```bash
python3 -c "
import yaml
for f in ['eval','eval-full']:
    d = yaml.safe_load(open(f'.github/workflows/{f}.yml'))
    print(f'{f}.yml OK — jobs:', list(d['jobs']))
"
```

## What each one does

| File | Trigger | Needs a model? | Blocks merge? | Runtime |
|---|---|---|---|---|
| `eval.yml` | every PR + push to main | no | **yes** | ~5s |
| `eval-full.yml` | weekly + manual | yes (Ollama) | no | ~10min |

`eval.yml` runs four things: a guard that fails if heavy dependencies leak into
the model-free layers, the 72 unit tests, the offline eval gate, and a
clean-install check that `requirements.txt` actually produces a working
environment.

Note that these only ever run once the repo is pushed to GitHub. Nothing here
runs locally — to reproduce the PR gate on your own machine, run the same three
commands the workflow runs:

```bash
python3 -m unittest discover -s tests -t . -v
python3 -m eval.run_offline_eval
python3 scripts/mutation_check.py
```
