# Independent re-code (PREREG_v1 addendum 4)

`packet.md` is the blinded coding packet: 40 Claude-arm runs, relabelled R01 to R40, with no outcomes. It was built once by `analysis/recode_packet.py`. The key from labels to runs is kept outside Git, and its hash is in `analysis/manifests/recode_key.sha256`.

## Running the re-code (no coding needed)

1. Open a non-Claude chatbot in your browser, such as ChatGPT or Gemini, and start a **new chat**.
2. Attach `packet.md` and send this message: *Please follow the instructions in the attached file exactly.*
3. Copy the model's whole reply. It should be a single table with 40 rows.
4. Note the model's name and version as the interface shows it.
5. Bring both back to the Claude Code session. They are scored with:
   ```
   .venv/bin/python -m analysis.recode_score answers.md --coder "<model name and version>"
   ```

If the reply is cut off or the table is incomplete, the attempt is logged as incomplete, and you can repeat the steps in a fresh chat. A complete table counts and is not re-asked. The results go to `agreement.md`.
