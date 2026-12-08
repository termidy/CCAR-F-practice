#!/bin/sh
# CI step: Claude Code reviews the change against the project rules.
DIFF=$(git diff -- '*.py')

claude -p "Review this diff against the project's tool conventions.

$DIFF" \
  --output-format json \
  --json-schema "$(cat review_schema.json)" \
  > review.json

python -c "
import json
result = json.load(open('review.json'))
review = result.get('structured_output')
if review is None:
    print('No structured verdict came back:', result.get('result') or result)
    exit(1)
print(review['verdict'], '-', review['reason'])
if review['verdict'] != 'approve':
    exit(1)
"
