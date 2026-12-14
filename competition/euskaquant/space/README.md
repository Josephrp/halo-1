---
title: EuskaQuant
emoji: 🧮
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
---

# EuskaQuant

Materialize a configurable percentage of any base model with a trained writer model — on **your
own** GPU provider (Hugging Face Jobs, Modal, or Daytona), published to **your** gated
Hugging Face repo. Enter your tokens in the Connect tab; they stay in your browser session and
are forwarded only to the provider SDK / the remote job.

Built on Halo (https://github.com/whitecircle/halo) for the **White Circle Halo Competition** —
team lead: @Josephrp. See `competition/euskaquant/README.md` in the submission repo for the
architecture and runbook.

**Price warning:** GPU jobs bill per second/hour while they run, including the image pull, and
gated repos need your approval for downloads. Set a budget cap in the app; it refuses to launch
above the estimate.
