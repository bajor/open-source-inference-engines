# Open-source inference engines

A curated catalog of open-source software that runs machine-learning models:
LLM serving engines, local and on-device runtimes, inference libraries,
compilers, model servers, and engines for speech, image, embedding and
decision models.

Every entry meets the [inclusion criteria](#inclusion-criteria). The data
lives in [`data/`](data/), one TOML file per category.

## Inclusion criteria

An entry must meet all of these:

1. **It runs inference.** Its main job is running trained machine-learning
   models: an engine, runtime, inference library, compiler, model server,
   packaged local runner, or a system that distributes inference across
   devices or servers.
2. **It is open source.** The code is public under an
   [OSI-approved license](https://opensource.org/licenses) (accepted ids:
   `OSI_LICENSES` in `scripts/catalog.py`, extended on demand), checked against
   the project's LICENSE file. When a project is also offered under other
   terms, such as a commercial license, the entry lists only its OSI-approved
   licenses.
3. **It is reusable.** It ships as software you can install and point at
   models through a CLI, an API or a library. Out of scope: courses and lists,
   chat front ends that call another engine, agents, API gateways, model
   converters, quantization toolkits, kernel and tensor libraries, and general
   tensor frameworks.

Archived and inactive projects stay listed while they meet the criteria. A
project whose repository becomes temporarily unavailable stays listed with the
reason shown, as ONNX Runtime has been since its repositories went private
around 2026-11-18. Notable projects that fail a criterion are listed with the
reason in [`data/excluded.toml`](data/excluded.toml). Rule-based inference
engines (expert systems) and probabilistic programming are outside the scope
of this list.

## Contributing

1. Create a virtual environment with the pinned tools, using the Python version
   in `.python-version`:
   `python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`.
   `make` uses `.venv` when it exists.
2. Add or edit an `[[engine]]` entry in `data/engines/<category>.toml`, or a
   `[[project]]` entry in `data/excluded.toml`. The fields and their rules are
   defined once, in `scripts/catalog.py` (`ENGINE_SCHEMA` and the record
   classes); `make check` reports the entries that break them.
3. Run `make check` and open a pull request.

## License

[MIT](LICENSE)
