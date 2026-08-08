# AWS setup and teardown for Bedrock mode

Local mode needs none of this. Everything here exists only so that
`crm-assistant --mode bedrock` works, and all of it is removable in under a
minute.

## What this creates

| Resource | Why | Ongoing cost |
|---|---|---|
| One IAM user (or role) with `bedrock-invoke-policy.json` attached | The credential the app signs requests with | **$0** |
| One access key for that user | Read by boto3 from `~/.aws/credentials` | **$0** |
| Model access enabled for Anthropic in the Bedrock console | AWS requires per-account, per-region opt-in before a model can be invoked | **$0** |

**There is no deployed infrastructure.** No Lambda, no API Gateway, no S3
bucket, no OpenSearch collection, no VPC. The application runs on the machine
doing the demo and calls `bedrock-runtime` directly, so the only AWS cost is
per-token inference, and nothing accrues while the demo is not running. This is
a deliberate choice — see the README's "Why no deployed infrastructure" section.

## Setup (about 5 minutes)

1. **Enable model access.** Bedrock console → your region (`eu-central-1`) →
   *Model access* → enable **Anthropic → Claude Haiku 4.5**. This is an account
   setting; without it every call returns `AccessDeniedException`.

2. **Create the identity.** IAM → Users → Create user (no console access) →
   attach an inline policy pasted from
   [`bedrock-invoke-policy.json`](bedrock-invoke-policy.json). The policy grants
   exactly two actions on exactly one model, and a condition pins it to EU
   regions, so a leaked key cannot invoke a different model or call outside the
   EU.

3. **Create an access key** for that user and store it locally:

   ```bash
   aws configure --profile crm-assistant     # paste the key and secret here
   ```

   Then set `AWS_PROFILE=crm-assistant` in `.env`. Credentials live in
   `~/.aws/credentials`, never in this repository — `.env` holds only the
   profile *name*.

4. **Verify:**

   ```bash
   make bedrock-check
   ```

   This makes one real 1-token call (about $0.00002) and reports whether the
   model is genuinely reachable. Nothing else in the system probes AWS by
   default.

## Teardown — do this after the demo

```bash
aws iam delete-access-key --user-name <user> --access-key-id <key-id>
aws iam delete-user-policy --user-name <user> --policy-name <policy-name>
aws iam delete-user --user-name <user>
rm -rf .usage/                      # local spend ledger, not an AWS resource
```

Optionally disable model access again in the Bedrock console.

> **Delete the access key.** It is the only artefact of this assignment that can
> still incur charges if it leaks. Nothing else created here bills, and nothing
> keeps running: once the key is gone, the account is back to where it started.
