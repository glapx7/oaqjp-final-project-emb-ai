# Final project

This Flask application analyzes English text with IBM Watson NLP and displays five
emotion scores and the dominant emotion. The HTML template comes from the IBM
Skills Network starter repository.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python server.py
```

Open http://localhost:5000. Try `I think I am having fun`, then clear the field
and try again. Non-empty input is sent to the IBM Skills Network Watson endpoint
and requires network access. The lab does not require an API token for this endpoint.

## Verify

```sh
python -m unittest -v
python -m pylint server.py
WATSON_LIVE=1 python -m unittest -v
```

By default the tests use synthetic Watson responses. Set `WATSON_LIVE=1` to
also verify the five English examples against Watson.
