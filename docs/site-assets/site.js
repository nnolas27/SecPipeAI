"use strict";
// All core documentation works with JavaScript disabled.
for (const section of document.querySelectorAll(".snippet")) {
  const code = section.querySelector("pre code");
  if (!code || !navigator.clipboard || !window.isSecureContext) continue;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy";
  button.textContent = "Copy";
  button.setAttribute("aria-label", "Copy " + section.querySelector("header").textContent.trim());
  const status = document.createElement("span");
  status.setAttribute("role", "status");
  status.className = "copy-status";
  const header = section.querySelector("header");
  header.append(status, button);
  let reset;
  button.addEventListener("click", async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = "Copied";
    } catch {
      status.textContent = "Select the text to copy.";
    }
    reset = setTimeout(() => { status.textContent = ""; }, 2600);
  });
}
