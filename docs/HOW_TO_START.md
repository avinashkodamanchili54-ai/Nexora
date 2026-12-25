# How to start Krishi Sakhi

Use this after a Mac restart, or when something has stopped.

## Which parts you need

| You want | Start these |
|---|---|
| Web app only | 1 and 2 |
| Farmers calling Sakhi | 3, 4 and 5 |
| Sakhi calling farmers about alerts | 1, 3, 4 and 5 |
| Everything | 1 to 5 |

## Before you start

Check what is already running. Starting a part twice gives the error "address already in use".

```bash
curl http://localhost:8000/api/health/db
```

```bash
curl http://localhost:8100/health
```

`"ok":true` means that server is running. "Failed to connect" means you must start it.

## Start

Open the Terminal app. Use a **new tab for each command** (Command + T) and keep every tab open.

### 1. Main server: app, database and alerts

```bash
cd /Users/bokkadhanaraju/Documents/Nexora/Nexora/backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000 --reload --reload-dir app
```

### 2. Web page

```bash
cd /Users/bokkadhanaraju/Documents/Nexora/Nexora/frontend && npm run dev -- --port 5173 --strictPort
```

Open <http://localhost:5173> in your browser.

### 3. Phone server: farmer calls

```bash
cd /Users/bokkadhanaraju/Documents/Nexora/Nexora/backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100 --reload --reload-dir app
```

### 4. Tunnel: connects Exotel to this Mac

**First check whether it is already on:**

```bash
pgrep -fl "cloudflared tunnel"
```

If a line appears, the tunnel is on. **Do not start it again and do not stop it.** If nothing appears, start it:

```bash
cloudflared tunnel --url http://localhost:8100
```

It prints an address like `https://some-words.trycloudflare.com`. This address is new every time, so now do "After a new tunnel address" below.

**Never use port 8000 here.** That would put logins and farmer records on the internet.

### 5. Keep the Mac awake

```bash
caffeinate -i
```

Keep the Mac plugged in, online and with the lid open.

## After a new tunnel address

Calls do not work until all of these are done.

1. Open `backend/.env`. Change the `PHONE_PUBLIC_URL=` line to the new address and save.
2. Stop servers 1 and 3 with Control + C, then start them again.
3. Print the private addresses for Exotel. Put your new address in this command:

   ```bash
   cd /Users/bokkadhanaraju/Documents/Nexora/Nexora/backend && ../.venv/bin/python scripts/exotel_urls.py https://some-words.trycloudflare.com
   ```

4. Copy the last line, which starts with `wss://`. Do not share it: anyone who has it can use Sakhi and your credit.
5. In [Exotel](https://my.exotel.com), open App Bazaar, then the "krishi8 Landing Flow". Paste it in the **Voicebot** step and press **Save**.

## Check that the tunnel works

Put your address in this command:

```bash
curl https://some-words.trycloudflare.com/health
```

| You see | Meaning |
|---|---|
| `"ok":true,"guide_ready":true` | Ready for calls |
| `"guide_ready":false` | Wait some seconds and try again |
| "Could not resolve host" | Wrong or old address, or the tunnel is off |
| An error page or 502 | The tunnel is on, but the phone server (3) is off |

Then call your Exotel number from any phone.

## Stop

Click the tab and press **Control + C**. Stopping the tunnel means a new address next time.

## Problems

| Problem | Do this |
|---|---|
| "Address already in use" | It is already running. Use it, and do not start it again |
| The page says "failed to fetch" | Start the main server (1) |
| `"database":"down"` | Check the internet. If Supabase paused the project, open it at supabase.com and restore it |
| A call connects but Sakhi is silent | Check the tunnel, then the address in Exotel |
| No alert calls | `ALERT_CALLS=on` is needed in `backend/.env`, and the farmer must tick "Call my phone about new alerts" |

Keep passwords and keys only in `backend/.env`. Never put them in this file.
