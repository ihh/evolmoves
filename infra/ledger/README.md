# EvolBrew ledger — AWS (SAM) backend

Serverless deployment of the EvolBrew crowdsourcing ledger. The same pure handlers
(`ts/ledger/ledger-handlers.ts`) and route table (`ts/ledger/dispatch.ts`) that the
node:http server (`ts/ledger/server.ts`) uses run here as AWS Lambdas over a
`DynamoDbStore` (`ts/ledger/dynamodb-store.ts`) — one code path, two transports.

> **Nothing here has been deployed.** These are the exact steps a human runs with
> live AWS credentials. This directory is IaC + a build recipe only; the agent that
> wrote it made **no** AWS API calls.

## What gets provisioned (`template.yaml`)

| Resource | Purpose |
|---|---|
| `ManifestsTable` (+ `DataTokenIndex`, `BoardTokenIndex` GSIs) | manifests by id; `getManifestByToken` resolves either capability token |
| `BlocksTable` (+ `ManifestIndex` GSI) | blocks by id; `listBlocksByManifest` = one GSI query; `confirmers` is a map for atomic dedup adds |
| `KeyClaimsTable` | append-only mutual key-claims |
| `ReputationTable` | per-signer EigenTrust rank |
| `LedgerHttpApi` (API Gateway HTTP API v2) | fronts all routes → the proxy Lambda |
| `LedgerApiFunction` | the proxy Lambda (`index.handler`) — every route through `dispatchLedgerRequest` |
| `LedgerRecomputeFunction` | the scheduled Lambda (`index.scheduledHandler`) — reputation recompute on an EventBridge cron |

All tables are `PAY_PER_REQUEST` (no capacity planning). IAM is least-privilege: the
API Lambda gets CRUD on the four tables (SAM's `DynamoDBCrudPolicy` includes the
tables' `index/*` ARNs, covering GSI queries); the recompute Lambda gets read on
blocks + key-claims and CRUD on reputation only.

## Prerequisites

- AWS CLI + **SAM CLI** installed and `aws configure`d (or `AWS_PROFILE` set) with a role
  that can create DynamoDB tables, Lambda functions, an HTTP API, EventBridge rules, and IAM roles.
- Node 20 + `npm install` at the repo root (bundles the Lambda with the repo's toolchain).

## 1. Build the Lambda bundle

From the **repo root**:

```bash
npm run build:lambda
```

This runs esbuild → `dist/lambda/index.js` (a single CJS bundle exporting `handler` +
`scheduledHandler`) plus a `dist/lambda/package.json` (`{"type":"commonjs"}`, so the
bundle loads as CJS despite the repo being an ES module). `@aws-sdk/*` is marked
external — the Node 20 Lambda runtime already ships AWS SDK v3, so it is not bundled
(keeps the artifact ~50 KB). `@noble/hashes` (the crypto) **is** bundled. `dist/` is
gitignored.

`template.yaml`'s `CodeUri` points at `../../dist/lambda/`, so SAM packages that directory.

## 2. Build + deploy with SAM

From **this directory** (`infra/ledger/`):

```bash
# validate (offline; already run by the author)
sam validate --lint

# package the CodeUri + synthesize the deployable template
sam build

# first deploy — interactive; pick stack name, region, confirm the IAM changes
sam deploy --guided
```

`sam deploy --guided` writes `samconfig.toml`; subsequent deploys are just `sam deploy`.

### Parameters (override at `--guided` prompts or via `--parameter-overrides`)

| Parameter | Default | Meaning |
|---|---|---|
| `Stage` | `dev` | HTTP API stage + resource-name suffix |
| `TablePrefix` | `evolbrew-ledger` | table-name prefix (**must** equal the Lambdas' `LEDGER_TABLE_PREFIX`; the template wires this automatically) |
| `LedgerAnchors` | `''` | `LEDGER_ANCHORS="pubkeyHex:weight,..."` — pre-trusted EigenTrust anchors |
| `LedgerThreshold` | `1` | scheduler confirmation-reputation threshold |
| `LedgerCooldownMs` | `30000` | scheduler per-block cooldown (ms) |
| `LedgerGpuAlpha` | `0.5` | CPU→GPU reputation discount |
| `RecomputeSchedule` | `rate(1 hour)` | EventBridge schedule for the recompute Lambda |

Example non-interactive deploy:

```bash
sam deploy \
  --stack-name evolbrew-ledger-dev \
  --resolve-s3 --capabilities CAPABILITY_IAM \
  --parameter-overrides \
    Stage=dev TablePrefix=evolbrew-ledger \
    'LedgerAnchors=<maintainerPubkeyHex>:5' \
    RecomputeSchedule='rate(1 hour)'
```

On success the `ApiBaseUrl` output is the base URL for `LedgerClient`
(`ts/ledger/ledger-client.ts`) and the web app's ledger endpoint.

## Environment variables each Lambda reads

Set by `template.yaml` (`Globals.Function.Environment`) — listed so you can override or debug:

| Var | Source | Used by |
|---|---|---|
| `LEDGER_TABLE_PREFIX` | `TablePrefix` param | both — resolves the four table names (`tableNamesFromEnv`) |
| `LEDGER_TABLE_{MANIFESTS,BLOCKS,KEYCLAIMS,REPUTATION}` | (optional overrides) | both — explicit table-name override, else the prefix |
| `LEDGER_ANCHORS` | `LedgerAnchors` param | recompute (EigenTrust anchors) |
| `LEDGER_THRESHOLD`, `LEDGER_COOLDOWN_MS` | params | API (`/work` scheduler) |
| `LEDGER_GPU_ALPHA` | param | API (`/leaderboard`) |
| `AWS_REGION` | Lambda runtime (auto) | both — DynamoDB client region |

The AWS credentials + region come from the Lambda execution role at runtime; no keys
are baked into the template.

## Local testing before deploy

The `DynamoDbStore` contract test runs against **DynamoDB Local** (never real AWS):

```bash
# via Docker (if available):
docker run -d -p 8000:8000 amazon/dynamodb-local
# or the standalone jar (java -jar DynamoDBLocal.jar -inMemory -port 8000)

DYNAMODB_ENDPOINT=http://localhost:8000 AWS_REGION=us-east-1 \
  AWS_ACCESS_KEY_ID=dummy AWS_SECRET_ACCESS_KEY=dummy \
  npx jest --testPathIgnorePatterns '/node_modules/' --testPathPattern ledger-dynamodb-store
```

Without `DYNAMODB_ENDPOINT` the suite skips with a console note. The Lambda adapter
unit test (`ledger-lambda.test.ts`) runs unconditionally over an in-memory store.

You can also invoke the handlers locally with SAM + Docker (optional):

```bash
sam local start-api    # serves the HTTP API on localhost (needs Docker)
```

## Teardown

```bash
sam delete --stack-name evolbrew-ledger-dev
```
