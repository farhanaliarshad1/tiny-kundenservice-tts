# Vendored third-party code

Training code is vendored here (instead of patching the git-ignored `upstream/` clones) so that training is reproducible.
The first commit adds every file unchanged; our changes come in later commits and are listed in each folder's `NOTICE`.

| Folder | Source | Version | License |
|---|---|---|---|
| `tiny_voca/` | [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca) `src/tiny_voca/` | commit `789f433` | Apache-2.0 (`tiny_voca/LICENSE`) |
| `apptor_tinyvoca/` | [apptor/apptor-tiny-tts](https://huggingface.co/apptor/apptor-tiny-tts) `tinyvoca/` (German front end: text, G2P, normalizer) | as downloaded 2026-12-02 | Apache-2.0 (`apptor_tinyvoca/LICENSE`) |
