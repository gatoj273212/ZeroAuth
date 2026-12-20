"use strict";
(() => {
  const add = document.getElementById("addPasskey");
  const button = add || document.getElementById("usePasskey");
  const message = document.getElementById("passkeyStatus");
  const check = document.getElementById("checkDevice");
  if (check) check.onclick = async () => {
    try {
      if (location.hostname !== "localhost" || !window.PublicKeyCredential?.parseCreationOptionsFromJSON)
        throw Error("Open localhost:8080 in a browser with WebAuthn JSON support.");
      const ready = await PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable();
      message.textContent = ready
        ? "Built-in verification available. Add a passkey, sign out and use it to confirm device sign-in."
        : "No built-in verifier reported. Check Windows Hello settings or use an external authenticator.";
    } catch (error) { message.textContent = error.message; }
  };
  button.onclick = async () => {
    button.disabled = true;
    const api = window.ZeroAuthAPI;
    const route = "/api/passkeys/" + (add ? "register" : "login");
    try {
      if (!window.PublicKeyCredential?.parseCreationOptionsFromJSON || location.hostname !== "localhost")
        throw Error("Open localhost:8080 in a browser with passkey JSON support.");
      const username = document.getElementById("loginUsername")?.value.trim();
      if (!add && !username) throw Error("Enter your username first.");
      message.textContent = "Waiting for device verification\u2026";
      const {id, options} = await api.post(route + "/options", add ? {} : {username});
      const key = add
        ? await navigator.credentials.create({publicKey: PublicKeyCredential.parseCreationOptionsFromJSON(options)})
        : await navigator.credentials.get({publicKey: PublicKeyCredential.parseRequestOptionsFromJSON(options)});
      await api.post(route + "/finish", {id, credential: key.toJSON()});
      message.textContent = add ? "Passkey added." : "Signed in.";
      if (!add) {
        api.clearSession();
        location.assign("dashboard.html");
      }
    } catch (err) { message.textContent = err.message; }
    finally { button.disabled = false; }
  };
})();
