.PHONY: up down test train export logs demo
up:
	docker compose up --build -d
down:
	docker compose down
test:
	docker compose run --rm --no-deps app pytest -q -p no:cacheprovider
train:
	docker compose exec app python -m nvda.cli train
export:
	docker compose exec app python -m nvda.cli export-evidence /evidence/export
	docker compose cp app:/evidence/. evidence/runtime
logs:
	docker compose logs -f app
demo:
	docker compose --profile mock up --build -d
