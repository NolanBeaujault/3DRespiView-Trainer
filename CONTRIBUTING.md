# Contributing

How the code and the documentation of 3DRespiView are written. The same rules apply to the
[Trainer](https://github.com/NolanBeaujault/3DRespiView-Trainer) and to the Viewer.

The test of a good documentation: **someone who has never seen the project follows the README and
the tutorials, and gets the same result without asking anyone.** If they cannot, the documentation is
wrong and must be fixed, not explained in person.

## Rules that must never be broken

- No patient data in this repository (it is public): no IR image, no session, no dataset. Data lives
  in `../3DRespiView-Results/`, which is never in git.
- No identifying data anywhere: no name, birth date or file number. A `participantId` such as `A704`
  is a study code.
- No private key (`.pem`, RSA) and no `.env` committed.
- When something is missing or differs from a specification, say so and propose a fix. Never invent a
  file format.

## Documentation

Four kinds of pages, each with one job (the [Diátaxis](https://diataxis.fr/) split, also used by the
[Spinal Cord Toolbox](https://spinalcordtoolbox.com/)):

| Kind | Answers | Where |
|---|---|---|
| Tutorial | "Show me, start to finish" | `docs/tutorials/`, numbered, synthetic data only |
| How-to | "How do I do X?" (a task, for someone who knows the basics) | `docs/how-to/` |
| Reference | "What exactly is this option / column / file?" | `docs/reference/` and the `--help` of each script |
| Explanation | "Why is it done this way?" | `docs/explanation/` |

- **README**: what the project is, a figure of the data flow, the install in a few commands, then
  links. It fits on two screens.
- **Tutorials** run on synthetic data, so anyone can follow them without access to the hospital. Each
  one gives the exact commands and what you should see (numbers, files, a screenshot). A test runs
  the same commands: when the tutorial breaks, the tests fail.
- **Reference** is written once, next to the code: the `argparse` help of a script *is* its reference.
  The docs link to it instead of copying it.
- Short sentences, no marketing words ("robust", "seamless", "powerful"), no emoji. Say what happens
  and why; stop there.

## Code

Model file: `scripts/pipeline.py`.

- **Functions first.** A class only when data and the operations on it travel together through the
  program (a session being read, a Pydantic schema). No inheritance chains.
- **One file, one step** of the data's journey. Past about 400 lines, ask whether it does two things.
- **Module docstring**: what the file is for, how to run it, and the data it reads and writes (paths,
  formats, array shapes, units).
- **Function docstring**: one sentence on what it does. `Parameters:` / `Returns:` only when the
  types, shapes or units are not obvious from the names.
- **Comments say why**, not what: why this threshold, why this fallback, why this order. A comment
  that repeats the code is deleted.
- **Long functions are numbered**: `# 1. ...`, `# 2. ...`, matching the steps listed in the docstring.
- **Names carry units**: `duration_s`, `depth_mm`, `val_ratio`.
- Simple, explicit code over clever code. Standard library, numpy and scipy are fine.

Code, comments and documentation are in English. The messages the clinical team reads (dashboard,
command-line output of the Viewer scripts) are in French.

## Checking a change

```bash
python3 -m unittest discover -s tests      # all tests (Ultralytics replaced by a stand-in)
```

Commits: one logical change per commit, message in the imperative ("Reuse the split of a dataset").
