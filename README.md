# AI extractor agent

**NLP entity extraction** microservice (powered by **spaCy**) for italian narrative text. Analyzes raw text and returns structured entities, states, relationships, events, knowledge and facts, ready to be sent to a memory service.

## Index

- [Prerequisites](#prerequisites)
- [Configuration](#configuration)
- [Run the agent](#run-the-agent)
- [Customize patterns](#customize-patterns)
- [Tests](#tests)
- [Debug in VSCode](#debug-in-vscode)

---

## Prerequisites

- Python == 3.13
- [uv](https://docs.astral.sh/uv/getting-started/installation) and [pip](https://pip.pypa.io/en/stable/installation) installed

[↑ index](#index)

---

## Configuration

Init **virtualenv** and install dependencies with:

```bash
uv python install 3.13
uv venv --python 3.13
source .venv/bin/activate
uv sync
```

Create your ```.env``` file by copying:

```bash
cp env.dist .env
```

Then, customize it if needed (e.g. **app port**, **spaCy model** and so on).

Now, use the built-in `Makefile` to download **spaCy model**:

```bash
make setup
```

[↑ index](#index)

---

## Run the agent

Ensure you already have installed the spaCy model.

If you want to run the service through your local **uvicorn** to customize host or port:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 9501 --reload
```

If you prefer, there is a **shortcut** in the `Makefile`:

```bash
make dev
```

Check if app is up & running (healthcheck)

```bash
curl "http://localhost:9501"
```

You can test the extraction with this simple (italian) payload:

```bash
curl -XPOST "http://localhost:9501/extract" \
--header "Content-Type: application/json" \
--data '{
    "text": "Rick Grimes si risveglia dal coma nell ospedale di King County. Il corridoio è pieno di cadaveri. Rick è confuso e spaventato. Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso. Insieme fuggono da migliaia di vaganti che invadono le strade della città distrutta. Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes. Carl diventa il suo specchio: cresce in fretta, perde l’innocenza, impara cosa significa sopravvivere. Rick diventa leader non perché lo vuole, ma perché qualcuno deve prendere decisioni impossibili",
    "known_entity_names": [],
    "language": "it"
  }' | python3 -m json.tool
```

The response will be something like this payload:

```json
{
    "entities": [
        {
            "name": "Rick Grimes",
            "entity_type": "character",
            "sub_type": "",
            "description": "Rick Grimes si risveglia dal coma nell ospedale di King County. Rick \u00e8 confuso e spaventato.",
            "confidence": 1.0,
            "spacy_label": "PER",
            "start_char": 0,
            "end_char": 11
        },
        {
            "name": "King County",
            "entity_type": "location",
            "sub_type": "",
            "description": "Rick Grimes si risveglia dal coma nell ospedale di King County.",
            "confidence": 1.0,
            "spacy_label": "LOC",
            "start_char": 51,
            "end_char": 62
        },
        {
            "name": "Lori Grimes",
            "entity_type": "character",
            "sub_type": "",
            "description": "Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes.",
            "confidence": 1.0,
            "spacy_label": "PER",
            "start_char": 325,
            "end_char": 336
        },
        {
            "name": "Carl Grimes",
            "entity_type": "character",
            "sub_type": "",
            "description": "Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes. Carl diventa il suo specchio:",
            "confidence": 1.0,
            "spacy_label": "PER",
            "start_char": 350,
            "end_char": 361
        },
        {
            "name": "Glenn Rhee",
            "entity_type": "character",
            "sub_type": "",
            "description": "Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso.",
            "confidence": 1.0,
            "spacy_label": "PER",
            "start_char": 183,
            "end_char": 193
        },
        {
            "name": "Atlanta",
            "entity_type": "location",
            "sub_type": "",
            "description": "Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso.",
            "confidence": 1.0,
            "spacy_label": "LOC",
            "start_char": 161,
            "end_char": 168
        }
    ],
    "state_changes": [
        {
            "entity_name": "Rick Grimes",
            "state_key": "afraid",
            "category": "mental",
            "state_value": "afraid",
            "severity": 0.5,
            "implications": [
                "may_flee",
                "reduced_courage"
            ],
            "supersedes": ""
        },
        {
            "entity_name": "Rick Grimes",
            "state_key": "confused",
            "category": "mental",
            "state_value": "confused",
            "severity": 0.5,
            "implications": [
                "may_act_randomly",
                "reduced_perception"
            ],
            "supersedes": ""
        },
        {
            "entity_name": "Glenn Rhee",
            "state_key": "brave",
            "category": "mental",
            "state_value": "brave",
            "severity": 0.5,
            "implications": [
                "resistance_to_fear",
                "inspires_others"
            ],
            "supersedes": ""
        },
        {
            "entity_name": "Rick Grimes",
            "state_key": "leader",
            "category": "social",
            "state_value": "leader",
            "severity": 0.6,
            "implications": [
                "authority",
                "responsibility",
                "target"
            ],
            "supersedes": ""
        }
    ],
    "relationships": [
        {
            "source_name": "Rick Grimes",
            "target_name": "Glenn Rhee",
            "relationship_type": "FINDS",
            "details": "Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso."
        },
        {
            "source_name": "Rick Grimes",
            "target_name": "Glenn Rhee",
            "relationship_type": "MEETS",
            "details": "Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso."
        },
        {
            "source_name": "Rick Grimes",
            "target_name": "Lori Grimes",
            "relationship_type": "MARRIED_TO",
            "details": "Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes."
        },
        {
            "source_name": "Rick Grimes",
            "target_name": "Carl Grimes",
            "relationship_type": "PARENT_OF",
            "details": "Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes."
        },
        {
            "source_name": "Rick Grimes",
            "target_name": "Carl Grimes",
            "relationship_type": "FINDS",
            "details": "Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes."
        }
    ],
    "events": [
        {
            "description": "Rick Grimes si risveglia dal coma nell ospedale di King County.",
            "caused_by": "Rick Grimes",
            "affected_entities": [
                "King County"
            ],
            "event_type": "awakening"
        },
        {
            "description": "Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso.",
            "caused_by": "Rick Grimes",
            "affected_entities": [
                "Atlanta",
                "Glenn Rhee"
            ],
            "event_type": "discovery"
        },
        {
            "description": "Insieme fuggono da migliaia di vaganti che invadono le strade della citt\u00e0 distrutta.",
            "caused_by": "Rick Grimes",
            "affected_entities": [],
            "event_type": "travel"
        },
        {
            "description": "Rick trova sua moglie Lori Grimes e suo figlio Carl Grimes.",
            "caused_by": "Rick Grimes",
            "affected_entities": [
                "Carl Grimes",
                "Lori Grimes"
            ],
            "event_type": "discovery"
        },
        {
            "description": "Carl diventa il suo specchio:",
            "caused_by": "Carl Grimes",
            "affected_entities": [],
            "event_type": "transformation"
        },
        {
            "description": "cresce in fretta, perde l\u2019innocenza, impara cosa significa sopravvivere.",
            "caused_by": "Carl Grimes",
            "affected_entities": [],
            "event_type": "transformation"
        },
        {
            "description": "Rick diventa leader non perch\u00e9 lo vuole, ma perch\u00e9 qualcuno deve prendere decisioni impossibili",
            "caused_by": "Rick Grimes",
            "affected_entities": [],
            "event_type": "transformation"
        }
    ],
    "knowledge_updates": [],
    "facts": [
        "Rick diventa leader non perch\u00e9 lo vuole, ma perch\u00e9 qualcuno deve prendere decisioni impossibili",
        "Rick \u00e8 confuso e spaventato.",
        "Trova una pistola e cavalca verso Atlanta dove incontra Glenn Rhee, un ragazzo coraggioso.",
        "Il corridoio \u00e8 pieno di cadaveri."
    ],
    "language": "it",
    "sentences_analyzed": 9,
    "processing_time_ms": 16.18
}
```

[↑ index](#index)

---

## Customize patterns

In order to customize **italian patterns** to tune the extraction, open the file `app/agent/constants.py`.
Here you will find every mapping used by spaCy to handle italian sentences:

[↑ index](#index)

---

## Tests

Ensure you have ```pytest``` installed, otherwise:

```bash
uv pip install pytest
```

Then, launch tests with:

```bash
pytest tests/
```

[↑ index](#index)

---

## Debug in VSCode

To debug your Python microservice you need to:

- Install **VSCode**
- Ensure you have **Python extension** installed
- Ensure you have selected the **right interpreter with virtualenv** on VSCode
- Click on **Run and Debug** menu and **create a launch.json file**
- From dropdown, select **Python debugger** and **FastAPI**
- Change the ```.vscode/launch.json``` created in the project root with this (customizing host and port if changed):

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "AI agent debug",
            "type": "debugpy",
            "request": "launch",
            "module": "uvicorn",
            "args": [
                "app.main:app",
                "--host", "0.0.0.0",
                "--port", "9501",
                "--reload"
            ],
            "envFile": "${workspaceFolder}/.env",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "justMyCode": true
        }
    ]
}
```

- Put some breakpoint in the code, then press the **green play button**
- Call the API to debug

[↑ index](#index)

---

Made with ♥️ by Alessandro Orrù
