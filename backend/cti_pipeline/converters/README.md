# Converters — API key setup

Each converter ingests data from one CTI source. Three of them require an API key.

## Where to get keys

| Source | Sign-up |
|---|---|
| MalwareBazaar | https://auth.abuse.ch/ → generate Auth-Key |
| ThreatFox | https://auth.abuse.ch/ (same Auth-Key works) |
| URLhaus | https://auth.abuse.ch/ (same Auth-Key works) |
| AlienVault OTX | https://otx.alienvault.com/ → API Integration tab |

The three abuse.ch services share one Auth-Key. AlienVault OTX uses a separate one.

## Where to put them

Put them in `backend/.env` (copy `backend/.env.example`). That file is ignored
by git and loaded automatically by the pipeline and the backend. If a key is
missing, `run_pipeline` skips that API source with a message.
**Never edit the source files to embed real keys.**

Environment variables set in the shell override the file:

```bash
# Linux / macOS
export OTX_API_KEY="your-otx-key"
export MALWAREBAZAAR_AUTH_KEY="your-abuseCh-key"
export THREATFOX_AUTH_KEY="your-abuseCh-key"
export URLHAUS_AUTH_KEY="your-abuseCh-key"

# Windows PowerShell
$env:OTX_API_KEY="your-otx-key"
$env:MALWAREBAZAAR_AUTH_KEY="your-abuseCh-key"
$env:THREATFOX_AUTH_KEY="your-abuseCh-key"
$env:URLHAUS_AUTH_KEY="your-abuseCh-key"
```

## Files in this directory

| File | Source | Mode |
|---|---|---|
| `malwarebazaar_dump.py` | MalwareBazaar | Bulk CSV dump |
| `malwarebazaar_API.py` | MalwareBazaar | API enrichment |
| `threatfox_dump.py` | ThreatFox | Bulk CSV dump |
| `threatfox_API.py` | ThreatFox | API enrichment |
| `urlhaus_dump.py` | URLhaus | Bulk CSV dump (TXT format) |
| `urlhaus_API.py` | URLhaus | API enrichment |
| `alienvault_API.py` | AlienVault OTX | API only (no public dump) |

The `_dump.py` files read CSV/TXT exports placed in `backend/data/raw/<source>/`.
The `_API.py` files require valid API keys and call live endpoints.

## Rate limits and policies

Each provider has a submission/usage policy. Respect them:

- URLhaus: https://urlhaus.abuse.ch/api/#policy
- MalwareBazaar: https://bazaar.abuse.ch/api/#policy
- ThreatFox: https://threatfox.abuse.ch/faq/#policy
- AlienVault OTX: see the OTX EULA at https://levelblue.com/terms/otx-eula

Commercial use of abuse.ch data requires a separate agreement with Spamhaus.
Commercial use of OTX requires a LevelBlue agreement. See the data licensing
section of the top-level README.
