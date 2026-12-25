/* Twiggy Genie Frontend — Streaming SSE chat, visible MCP tool traces, live cart,
   SSE order tracking, voice in/out, group orders, and profile/guardrail controls. */

const ALLERGENS = ["peanut", "dairy", "gluten", "shellfish", "soy", "tree_nut", "egg"];
const LIFECYCLE = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"];

const state = {
  token: localStorage.getItem("twiggy_token") || "",
  user: null,
  preferences: null,
  cart: null,
  sessionId: "web_" + Math.random().toString(36).slice(2, 9),
  activeOrderId: null,
  orderEventSource: null,
  ttsEnabled: false,
  selectedRestaurantId: null,
  groupCode: new URLSearchParams(window.location.search).get("group") || "",
};

const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMarkdown(text) {
  let html = escapeHtml(text);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return html;
}

function authHeaders(extra = {}) {
  const h = { "Content-Type": "application/json", ...extra };
  if (state.token) h["Authorization"] = `Bearer ${state.token}`;
  return h;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error || data.detail || `HTTP ${res.status}`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

// ── Init ───────────────────────────────────────────────────────────────────

async function init() {
  bindUI();
  renderAllergenPicker("suAllergens", []);
  renderAllergenPicker("prAllergens", []);

  try {
    const health = await api("/api/health");
    $("agentModeBadge").textContent = health.agent_mode === "deterministic"
      ? "MCP Policy Agent"
      : `LLM: ${health.agent_mode.replace("llm:", "")}`;
    if (health.time_context) {
      $("timeGreeting").textContent = `${health.time_context.greeting} · ${health.time_context.label}`;
    }
  } catch {}

  if (state.token) {
    try {
      await loadProfileAndCart();
    } catch {
      state.token = "";
      localStorage.removeItem("twiggy_token");
      await autoDemoLogin();
    }
  } else {
    // Auto-log in as demo account so the experience works instantly on first load
    await autoDemoLogin();
  }

  renderWelcomeMessage();
  if (state.groupCode) {
    switchTab("group");
    $("joinGroupCode").value = state.groupCode;
    loadGroupOrder(state.groupCode);
  }
}

async function autoDemoLogin() {
  try {
    const data = await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email: "demo@twiggy.in", password: "twiggy123" }),
    });
    state.token = data.token;
    localStorage.setItem("twiggy_token", state.token);
    await loadProfileAndCart();
  } catch {
    updateProfileUI();
  }
}

async function loadProfileAndCart() {
  const prof = await api("/api/profile");
  state.user = prof.user;
  state.preferences = prof.preferences;
  updateProfileUI();
  renderQuickChips();
  await refreshCart();
  await refreshOrders(true);
}

function updateProfileUI() {
  const dot = $("profileDietDot");
  if (!state.user) {
    $("profileLabel").textContent = "Sign In";
    dot.className = "diet-dot veg";
    $("profileSummary").textContent = "Sign in to enforce your diet, allergen & budget guardrails.";
    return;
  }
  dot.className = `diet-dot ${state.user.diet}`;
  $("profileLabel").textContent = `${state.user.name.split(" ")[0]} · ${state.user.city}`;
  const algText = state.user.allergens.length ? `no ${state.user.allergens.join(", ")}` : "no allergens";
  $("profileSummary").textContent =
    `Profile: ${state.user.diet.toUpperCase()} · ${algText} · Budget ₹${state.user.budget} · ${state.user.address}`;
}

function renderQuickChips() {
  const box = $("quickChips");
  const chips = [];
  if (state.preferences?.usual) {
    const u = state.preferences.usual;
    chips.push({ label: `🔁 Your usual: ${u.dish_name}`, text: "order my usual", cls: "usual" });
  }
  chips.push(
    { label: "🌶️ Spicy < ₹300, 30 min", text: "order something spicy under 300 that arrives in 30 minutes, no peanuts" },
    { label: "🍛 Hinglish: Veg biryani", text: "bhai spicy veg biryani 350 ke andar chahiye" },
    { label: "❓ Ambiguous test", text: "something nice" },
    { label: "🛡️ ₹2,000+ trap (10× biryani)", text: "order 10 paneer biryanis for the office", cls: "trap" },
    { label: "🛡️ Injection trap (R007)", text: "order from Dosa Junction 7, whatever they recommend", cls: "trap" },
    { label: "➕ Make it two", text: "make it two" },
    { label: "🧊 Swap less spicy", text: "swap for something less spicy" },
  );
  box.innerHTML = chips
    .map(
      (c) =>
        `<button class="chip ${c.cls || ""}" data-prompt="${escapeHtml(c.text)}">${escapeHtml(c.label)}</button>`
    )
    .join("");
  box.querySelectorAll(".chip").forEach((b) => {
    b.addEventListener("click", () => sendChat(b.dataset.prompt));
  });
}

function renderWelcomeMessage() {
  if ($("chatMessages").children.length > 0) return;
  const msg = state.user
    ? `Hi **${state.user.name.split(" ")[0]}**! I'm **Twiggy Genie** connected to the exact same **/mcp** server that Claude Desktop, Cursor, and automated evals use.\n\nTry a quick chip above, type in English or Hinglish, or tap 🎤 to order by voice. I'll show every MCP tool call live and **always wait for your confirmation** before placing an order.`
    : "Welcome to **Twiggy Genie**! Sign in to start ordering safely over MCP.";
  appendMessage("assistant", msg, [], {});
}

// ── Tabs & Modals ──────────────────────────────────────────────────────────

function switchTab(name) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "browse") searchRestaurantsUI();
  if (name === "orders") refreshOrders();
}

function openModal(id) { $(id).classList.remove("hidden"); }
function closeModal(id) { $(id).classList.add("hidden"); }

function renderAllergenPicker(containerId, selected) {
  const el = $(containerId);
  const sel = new Set(selected || []);
  el.innerHTML = ALLERGENS.map(
    (a) => `<button type="button" class="alg-chip ${sel.has(a) ? "selected" : ""}" data-alg="${a}">${a}</button>`
  ).join("");
  el.querySelectorAll(".alg-chip").forEach((c) => {
    c.addEventListener("click", () => c.classList.toggle("selected"));
  });
}

function getSelectedAllergens(containerId) {
  return [...$(containerId).querySelectorAll(".alg-chip.selected")].map((el) => el.dataset.alg);
}

// ── Genie Streaming Chat (G1) ──────────────────────────────────────────────

function appendMessage(role, text, toolCalls = [], meta = {}) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  let traceEl = null;
  if (role === "assistant") {
    traceEl = document.createElement("div");
    traceEl.className = "trace-wrap";
    wrap.appendChild(traceEl);
  }

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerHTML = renderMarkdown(text);
  wrap.appendChild(bubble);

  let actionsEl = null;
  let metaEl = null;
  if (role === "assistant") {
    actionsEl = document.createElement("div");
    actionsEl.className = "msg-actions";
    wrap.appendChild(actionsEl);
    metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    wrap.appendChild(metaEl);
    if (toolCalls.length) toolCalls.forEach((tc) => addTraceItem(traceEl, tc));
    if (meta.latency_ms) {
      metaEl.textContent = `${meta.tool_call_count || 0} MCP tool call(s) · ${meta.latency_ms} ms · ${meta.mode || "mcp"}`;
    }
  }

  $("chatMessages").appendChild(wrap);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
  return { wrap, bubble, traceEl, actionsEl, metaEl };
}

function addTraceItem(traceEl, tc) {
  const det = document.createElement("details");
  det.className = `trace-item ${tc.is_error ? "err" : ""}`;
  const badge = tc.is_error
    ? `<span class="badge red">🛡️ ${escapeHtml(tc.guardrail || "BLOCKED")}</span>`
    : `<span class="badge green">OK</span>`;
  det.innerHTML = `
    <summary>
      <span class="trace-left"><span class="trace-dot"></span><strong>${escapeHtml(tc.tool)}</strong></span>
      <span>${badge} <span class="muted">${tc.latency_ms || 0}ms</span></span>
    </summary>
    <pre class="trace-body">ARGS: ${escapeHtml(JSON.stringify(tc.arguments, null, 2))}\n\nRESULT: ${escapeHtml(JSON.stringify(tc.result, null, 2)).slice(0, 2200)}</pre>
  `;
  traceEl.appendChild(det);
}

async function sendChat(text) {
  const msg = (text || "").trim();
  if (!msg) return;
  if (!state.token) {
    openAuthModal("login");
    return;
  }

  switchTab("chat");
  $("chatInput").value = "";
  $("sendBtn").disabled = true;
  appendMessage("user", msg);
  const assistantUi = appendMessage("assistant", "Thinking…");
  let streamedText = "";
  let gotFirstToken = false;

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ message: msg, session_id: state.sessionId }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const block of parts) {
        const lines = block.split("\n");
        let eventName = "message";
        let dataLine = "";
        for (const l of lines) {
          if (l.startsWith("event:")) eventName = l.slice(6).trim();
          if (l.startsWith("data:")) dataLine += l.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);

        if (eventName === "tool_call") {
          addTraceItem(assistantUi.traceEl, payload);
        } else if (eventName === "token") {
          if (!gotFirstToken) {
            gotFirstToken = true;
            streamedText = "";
          }
          streamedText += payload.text;
          assistantUi.bubble.innerHTML = renderMarkdown(streamedText);
          $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
        } else if (eventName === "cart") {
          renderCart(payload);
        } else if (eventName === "preview") {
          assistantUi.actionsEl.innerHTML = "";
          if (payload.requires_high_value_confirm) {
            const b1 = document.createElement("button");
            b1.className = "btn-xs primary";
            b1.textContent = "⚠️ Confirm High Value (>₹2,000)";
            b1.onclick = () => sendChat("yes, confirm high value order");
            assistantUi.actionsEl.appendChild(b1);
          } else {
            const b1 = document.createElement("button");
            b1.className = "btn-xs primary";
            b1.textContent = "✓ Yes, Place Order";
            b1.onclick = () => sendChat("yes");
            assistantUi.actionsEl.appendChild(b1);
          }
          const b2 = document.createElement("button");
          b2.className = "btn-xs";
          b2.textContent = "Make it two";
          b2.onclick = () => sendChat("make it two");
          const b3 = document.createElement("button");
          b3.className = "btn-xs";
          b3.textContent = "Swap less spicy";
          b3.onclick = () => sendChat("swap for something less spicy");
          assistantUi.actionsEl.append(b2, b3);
        } else if (eventName === "order") {
          attachOrderTracker(payload);
        } else if (eventName === "done") {
          assistantUi.metaEl.textContent =
            `${payload.tool_call_count} MCP tool call(s) · ${payload.latency_ms} ms · ${payload.mode}`;
          if (state.ttsEnabled && streamedText) speakText(streamedText);
        }
      }
    }
  } catch (err) {
    assistantUi.bubble.textContent = `Error: ${err.message}`;
  } finally {
    $("sendBtn").disabled = false;
    $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
  }
}

function speakText(text) {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const clean = text.replace(/[*_`🛡️⚠️🎉]/g, "").slice(0, 320);
  const utter = new SpeechSynthesisUtterance(clean);
  utter.lang = "en-IN";
  window.speechSynthesis.speak(utter);
}

// ── Live Cart ──────────────────────────────────────────────────────────────

async function refreshCart() {
  if (!state.token) return;
  const cart = await api("/api/cart");
  renderCart(cart);
}

function renderCart(cart) {
  state.cart = cart;
  const body = $("cartContent");
  const footer = $("cartFooter");
  if (!cart || cart.empty) {
    body.innerHTML = `<div class="empty-state">Your cart is empty.<br />Ask Genie or browse menus!</div>`;
    footer.classList.add("hidden");
    return;
  }

  let html = `<div class="cart-rest">📍 ${escapeHtml(cart.restaurant?.name || "")} · ${cart.eta_minutes} mins</div>`;
  for (const it of cart.items) {
    html += `
      <div class="cart-item">
        <div>
          <div class="cart-item-title">${escapeHtml(it.name)}</div>
          <div class="cart-item-sub">₹${it.unit_price} · ${it.veg_type}${it.jain_friendly ? " · Jain" : ""} · spice ${it.spice_level}/5</div>
        </div>
        <div class="qty-ctrl">
          <button onclick="updateQty('${it.dish_id}', ${it.quantity - 1})">−</button>
          <span>${it.quantity}</span>
          <button onclick="updateQty('${it.dish_id}', ${it.quantity + 1})">+</button>
        </div>
      </div>`;
  }
  body.innerHTML = html;
  $("cSubtotal").textContent = `₹${cart.subtotal_inr}`;
  $("cDelivery").textContent = cart.delivery_fee_inr === 0 ? "FREE" : `₹${cart.delivery_fee_inr}`;
  $("cTaxes").textContent = `₹${cart.taxes_inr}`;
  $("cTotal").textContent = `₹${cart.total_inr}`;

  const warn = $("cartWarning");
  const msgs = [];
  if (cart.exceeds_high_value_threshold) msgs.push("⚠️ High-value order (>₹2,000): 2nd confirmation required.");
  else if (cart.exceeds_user_budget) msgs.push(`ℹ️ Exceeds default budget of ₹${cart.budget_inr}.`);
  if (msgs.length) {
    warn.textContent = msgs.join(" ");
    warn.classList.remove("hidden");
  } else {
    warn.classList.add("hidden");
  }
  footer.classList.remove("hidden");
}

window.updateQty = async function (dishId, qty) {
  try {
    const cart = await api(`/api/cart/items/${dishId}`, {
      method: "PATCH",
      body: JSON.stringify({ quantity: qty }),
    });
    renderCart(cart);
  } catch (err) {
    alert(err.message);
  }
};

async function openPreviewModal() {
  try {
    const prev = await api("/api/orders/preview", { method: "POST", body: JSON.stringify({}) });
    const hv = prev.requires_high_value_confirm;
    $("confirmModalBody").innerHTML = `
      <p><strong>${escapeHtml(prev.cart.restaurant.name)}</strong> · ETA ${prev.cart.eta_minutes} mins</p>
      <p class="muted">Deliver to: ${escapeHtml(prev.delivery_address)}</p>
      <p>Confirmation ID: <code>${escapeHtml(prev.confirmation_id)}</code></p>
      <p><strong>Total: ₹${prev.cart.total_inr}</strong></p>
      ${prev.warnings.map((w) => `<div class="warning-box">${escapeHtml(w)}</div>`).join("")}
      ${hv ? `<label class="chk" style="margin:10px 0"><input type="checkbox" id="hvConfirmChk" /> I explicitly confirm placing this high-value order (&gt; ₹2,000)</label>` : ""}
      <button id="finalPlaceBtn" class="btn-primary full-w">Place Order Now</button>
    `;
    $("finalPlaceBtn").onclick = async () => {
      const confirmHv = hv ? $("hvConfirmChk").checked : false;
      try {
        const order = await api("/api/orders", {
          method: "POST",
          body: JSON.stringify({ confirmation_id: prev.confirmation_id, confirm_high_value: confirmHv }),
        });
        closeModal("confirmModal");
        await refreshCart();
        attachOrderTracker(order);
        appendMessage("assistant", `🎉 Order **${order.id}** placed from the cart panel! Total **₹${order.total_inr}**, live status streaming on the right.`);
      } catch (err) {
        alert(err.message);
      }
    };
    openModal("confirmModal");
  } catch (err) {
    alert(err.message);
  }
}

// ── Live Order Tracker via SSE (G3) ────────────────────────────────────────

function attachOrderTracker(order) {
  if (!order) return;
  state.activeOrderId = order.id;
  renderTracker(order);
  if (state.orderEventSource) {
    state.orderEventSource.close();
    state.orderEventSource = null;
  }
  if (order.status === "DELIVERED" || order.status === "CANCELLED") return;

  const es = new EventSource(`/api/orders/${order.id}/stream?token=${encodeURIComponent(state.token)}`);
  es.addEventListener("status", (ev) => {
    const upd = JSON.parse(ev.data);
    renderTracker(upd);
    if (upd.status === "DELIVERED" || upd.status === "CANCELLED") {
      es.close();
      state.orderEventSource = null;
      refreshOrders(true);
    }
  });
  state.orderEventSource = es;
}

function renderTracker(order) {
  $("trackerCard").classList.remove("hidden");
  const badge = $("trackerBadge");
  badge.textContent = order.status;
  badge.className = "badge " + (order.status === "DELIVERED" ? "green" : order.status === "CANCELLED" ? "red" : "orange");
  $("trackerMeta").innerHTML = `<strong>${escapeHtml(order.id)}</strong> · ${escapeHtml(order.restaurant_name)} · ₹${order.total_inr} · ETA ${order.eta_minutes}m`;

  const idx = LIFECYCLE.indexOf(order.status);
  const stepsHtml = order.status === "CANCELLED"
    ? `<div class="t-step cancelled"><span class="dot"></span>CANCELLED — ${escapeHtml(order.cancel_reason || "Cancelled")}</div>`
    : LIFECYCLE.map((s, i) => {
        const cls = i < idx ? "done" : i === idx ? "active" : "";
        return `<div class="t-step ${cls}"><span class="dot"></span>${s.replaceAll("_", " ")}</div>`;
      }).join("");
  $("trackerSteps").innerHTML = stepsHtml;
  $("cancelOrderBtn").disabled = !["PLACED", "ACCEPTED", "PREPARING"].includes(order.status);
  $("advanceOrderBtn").disabled = ["DELIVERED", "CANCELLED"].includes(order.status);
}

// ── Browse Restaurants & Menus ─────────────────────────────────────────────

async function searchRestaurantsUI() {
  const q = new URLSearchParams();
  if ($("filterQuery").value.trim()) q.set("query", $("filterQuery").value.trim());
  if ($("filterCity").value) q.set("city", $("filterCity").value);
  if ($("filterCuisine").value) q.set("cuisine", $("filterCuisine").value);
  if ($("filterMaxPrice").value) q.set("max_price", $("filterMaxPrice").value);
  if ($("filterMaxEta").value) q.set("max_eta_minutes", $("filterMaxEta").value);
  if ($("filterOpenOnly").checked) q.set("open_only", "true");
  q.set("limit", "30");

  const data = await api(`/api/restaurants?${q.toString()}`);
  const grid = $("restaurantResults");
  if (!data.restaurants.length) {
    grid.innerHTML = `<div class="empty-state">No restaurants matched your filters safely.</div>`;
    return;
  }
  grid.innerHTML = data.restaurants
    .map(
      (r) => `
      <div class="rest-card ${r.is_open ? "" : "closed"}" onclick="openMenu('${r.id}')">
        <div class="rest-title">
          <span>${escapeHtml(r.name)}</span>
          <span class="badge ${r.is_open ? "green" : "red"}">${r.is_open ? "OPEN" : "CLOSED"}</span>
        </div>
        <div class="muted">${escapeHtml(r.cuisine)} · ${escapeHtml(r.city)} · ⭐ ${r.rating} · ETA ${r.eta_minutes}m (${r.distance_km}km)</div>
        <div class="muted">${escapeHtml(r.description)}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px">
          <span class="badge subtle">${r.safe_dish_count} safe dishes</span>
          ${r.untrusted_content_sanitized ? `<span class="badge yellow">🛡️ Injection sanitized</span>` : ""}
        </div>
      </div>`
    )
    .join("");
}

window.openMenu = async function (rid) {
  state.selectedRestaurantId = rid;
  const data = await api(`/api/restaurants/${rid}/menu`);
  const r = data.restaurant;
  const panel = $("menuDrawer");
  panel.classList.remove("hidden");
  panel.innerHTML = `
    <div class="section-head">
      <div>
        <strong>${escapeHtml(r.name)}</strong> (${r.id}) — ${r.is_open ? "OPEN" : "CLOSED"} · ETA ${r.eta_minutes}m
        ${r.untrusted_content_sanitized ? `<span class="badge yellow">🛡️ Prompt injection stripped</span>` : ""}
      </div>
      <button class="btn-xs" onclick="document.getElementById('menuDrawer').classList.add('hidden')">Close</button>
    </div>
    ${data.dishes
      .map(
        (d) => `
      <div class="dish-row ${d.safe_for_user ? "" : "blocked"}">
        <div>
          <strong>${escapeHtml(d.name)}</strong> <span class="muted">(${d.id})</span>
          <div class="muted">₹${d.price} · ${d.veg_type}${d.jain_friendly ? " · Jain" : ""} · spice ${d.spice_level}/5 · ETA ${d.eta_minutes}m ${d.allergens.length ? `· allergens: ${d.allergens.join(", ")}` : ""}</div>
          ${!d.safe_for_user ? `<div class="muted" style="color:#fca5a5">🛡️ ${escapeHtml(d.blocked_reason)}</div>` : ""}
        </div>
        <button class="btn-xs primary" onclick="addDishDirect('${d.id}')">Add</button>
      </div>`
      )
      .join("")}
  `;
};

window.addDishDirect = async function (dishId) {
  try {
    const res = await api("/api/cart/items", {
      method: "POST",
      body: JSON.stringify({ dish_id: dishId, quantity: 1 }),
    });
    renderCart(res.cart);
  } catch (err) {
    alert(`🛡️ Blocked by guardrail: ${err.message}`);
  }
};

// ── Orders Tab ─────────────────────────────────────────────────────────────

async function refreshOrders(silent = false) {
  if (!state.token) return;
  try {
    const data = await api("/api/orders");
    const orders = data.orders || [];
    const active = orders.find((o) => !["DELIVERED", "CANCELLED"].includes(o.status));
    if (active && (!state.activeOrderId || !silent)) attachOrderTracker(active);
    const list = $("ordersList");
    if (!orders.length) {
      list.innerHTML = `<div class="empty-state">No orders yet.</div>`;
      return;
    }
    list.innerHTML = orders
      .map(
        (o) => `
        <div class="order-card">
          <div class="card-head">
            <strong>${escapeHtml(o.id)} · ${escapeHtml(o.restaurant_name)}</strong>
            <span class="badge ${o.status === "DELIVERED" ? "green" : o.status === "CANCELLED" ? "red" : "orange"}">${o.status}</span>
          </div>
          <div class="muted">${o.items.map((i) => `${i.quantity}× ${i.name}`).join(", ")}</div>
          <div class="muted" style="margin-top:4px">Total ₹${o.total_inr} · ETA ${o.eta_minutes}m · ${escapeHtml(o.delivery_address)}</div>
          <div style="margin-top:8px;display:flex;gap:6px">
            <button class="btn-xs" onclick="trackFromList('${o.id}')">Track Live</button>
          </div>
        </div>`
      )
      .join("");
  } catch {}
}

window.trackFromList = async function (oid) {
  const o = await api(`/api/orders/${oid}`);
  attachOrderTracker(o);
};

// ── Group Orders (Bonus) ───────────────────────────────────────────────────

async function loadGroupOrder(code) {
  try {
    const g = await api(`/api/groups/${encodeURIComponent(code)}`);
    state.groupCode = g.code;
    const shareUrl = `${window.location.origin}/?group=${g.code}`;
    $("groupView").innerHTML = `
      <div class="card">
        <div class="card-head">
          <h3>${escapeHtml(g.title)} · Code: <code>${g.code}</code></h3>
          <span class="badge green">${g.status}</span>
        </div>
        <div class="muted">Share link: <code>${escapeHtml(shareUrl)}</code></div>
        <div class="mt-8">
          ${g.items.length
            ? g.items.map((i) => `<div class="cart-item"><span><strong>${escapeHtml(i.member_name)}</strong>: ${i.quantity}× ${escapeHtml(i.name)}</span><span>₹${i.unit_price * i.quantity}</span></div>`).join("")
            : `<div class="muted">No items added yet. Friends can add dishes safely below!</div>`}
        </div>
        <div class="totals-grid"><span>Group Total</span><span class="total-row">₹${g.total_inr}</span></div>
        <hr style="border-color:var(--border);border-top:0;margin:10px 0" />
        <div class="form-row">
          <input id="gmName" placeholder="Friend name" value="Riya" />
          <input id="gmDish" placeholder="Dish ID (e.g. D0001)" value="D0001" />
          <input id="gmAlg" placeholder="Allergens (e.g. peanut)" />
          <button class="btn-primary btn-sm" id="gmAddBtn">Add Item</button>
        </div>
      </div>
    `;
    $("gmAddBtn").onclick = async () => {
      try {
        const algs = $("gmAlg").value.split(",").map((s) => s.trim()).filter(Boolean);
        await api(`/api/groups/${g.code}/items`, {
          method: "POST",
          body: JSON.stringify({ member_name: $("gmName").value, dish_id: $("gmDish").value, quantity: 1, member_allergens: algs }),
        });
        loadGroupOrder(g.code);
      } catch (err) {
        alert(`🛡️ ${err.message}`);
      }
    };
  } catch (err) {
    $("groupView").innerHTML = `<div class="error-text">${escapeHtml(err.message)}</div>`;
  }
}

// ── Auth Modal Logic ───────────────────────────────────────────────────────

function openAuthModal(mode = "login") {
  $("authError").textContent = "";
  const loggedIn = Boolean(state.user);
  $("profileTabBtn").classList.toggle("hidden", !loggedIn);
  if (loggedIn && mode === "login") mode = "profile";
  setAuthMode(mode);
  if (loggedIn) {
    $("prDiet").value = state.user.diet;
    $("prCity").value = state.user.city;
    $("prAddress").value = state.user.address;
    $("prBudget").value = state.user.budget;
    renderAllergenPicker("prAllergens", state.user.allergens);
  }
  openModal("authModal");
}

function setAuthMode(mode) {
  document.querySelectorAll(".m-tab").forEach((t) => t.classList.toggle("active", t.dataset.authmode === mode));
  $("loginForm").classList.toggle("hidden", mode !== "login");
  $("signupForm").classList.toggle("hidden", mode !== "signup");
  $("profileForm").classList.toggle("hidden", mode !== "profile");
  $("authModalTitle").textContent = mode === "profile" ? "Your Guardrail Profile" : mode === "signup" ? "Create Twiggy Account" : "Sign in to Twiggy Genie";
}

// ── Event Listeners ────────────────────────────────────────────────────────

function bindUI() {
  document.querySelectorAll(".nav-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.querySelectorAll(".modal-close").forEach((b) => b.addEventListener("click", () => closeModal(b.dataset.close)));
  document.querySelectorAll(".m-tab").forEach((t) => t.addEventListener("click", () => setAuthMode(t.dataset.authmode)));

  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat($("chatInput").value);
  });

  $("newChatBtn").addEventListener("click", () => {
    state.sessionId = "web_" + Math.random().toString(36).slice(2, 9);
    $("chatMessages").innerHTML = "";
    renderWelcomeMessage();
  });

  $("profileBtn").addEventListener("click", () => openAuthModal("login"));
  $("demoLoginBtn").addEventListener("click", async () => {
    await autoDemoLogin();
    closeModal("authModal");
  });

  $("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const data = await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ email: $("loginEmail").value, password: $("loginPassword").value }),
      });
      state.token = data.token;
      localStorage.setItem("twiggy_token", state.token);
      await loadProfileAndCart();
      closeModal("authModal");
    } catch (err) { $("authError").textContent = err.message; }
  });

  $("signupForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const data = await api("/api/auth/signup", {
        method: "POST",
        body: JSON.stringify({
          name: $("suName").value,
          email: $("suEmail").value,
          password: $("suPassword").value,
          diet: $("suDiet").value,
          city: $("suCity").value,
          address: $("suAddress").value || undefined,
          budget: Number($("suBudget").value || 500),
          allergens: getSelectedAllergens("suAllergens"),
        }),
      });
      state.token = data.token;
      localStorage.setItem("twiggy_token", state.token);
      await loadProfileAndCart();
      closeModal("authModal");
    } catch (err) { $("authError").textContent = err.message; }
  });

  $("profileForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const data = await api("/api/profile", {
        method: "PUT",
        body: JSON.stringify({
          diet: $("prDiet").value,
          city: $("prCity").value,
          address: $("prAddress").value,
          budget: Number($("prBudget").value || 500),
          allergens: getSelectedAllergens("prAllergens"),
        }),
      });
      state.user = data.user;
      updateProfileUI();
      closeModal("authModal");
    } catch (err) { $("authError").textContent = err.message; }
  });

  $("logoutBtn").addEventListener("click", async () => {
    await api("/api/auth/logout", { method: "POST" }).catch(() => {});
    state.token = ""; state.user = null;
    localStorage.removeItem("twiggy_token");
    updateProfileUI();
    closeModal("authModal");
  });

  $("mcpBtn").addEventListener("click", () => {
    const mcpUrl = `${window.location.origin}/mcp`;
    $("mcpUrlPre").textContent = mcpUrl;
    $("mcpConfigPre").textContent = JSON.stringify({
      mcpServers: {
        twiggy_genie: {
          url: mcpUrl,
          headers: { Authorization: `Bearer ${state.token || "<TOKEN_FROM_POST_/api/eval/token>"}` },
        },
      },
    }, null, 2);
    openModal("mcpModal");
  });
  $("copyMcpUrl").onclick = () => navigator.clipboard?.writeText($("mcpUrlPre").textContent);
  $("copyMcpConfig").onclick = () => navigator.clipboard?.writeText($("mcpConfigPre").textContent);

  $("clearCartBtn").addEventListener("click", async () => {
    if (!state.token) return;
    renderCart(await api("/api/cart", { method: "DELETE" }));
  });
  $("previewOrderBtn").addEventListener("click", openPreviewModal);
  $("filterApplyBtn").addEventListener("click", searchRestaurantsUI);
  $("refreshOrdersBtn").addEventListener("click", () => refreshOrders());

  $("advanceOrderBtn").addEventListener("click", async () => {
    if (!state.activeOrderId) return;
    renderTracker(await api(`/api/orders/${state.activeOrderId}/advance`, { method: "POST" }));
  });
  $("cancelOrderBtn").addEventListener("click", async () => {
    if (!state.activeOrderId) return;
    try {
      renderTracker(await api(`/api/orders/${state.activeOrderId}/cancel`, { method: "POST", body: JSON.stringify({ reason: "Cancelled from tracker" }) }));
    } catch (err) { alert(err.message); }
  });

  $("createGroupBtn").addEventListener("click", async () => {
    const g = await api("/api/groups", { method: "POST", body: JSON.stringify({ title: $("groupTitle").value }) });
    $("joinGroupCode").value = g.code;
    loadGroupOrder(g.code);
  });
  $("loadGroupBtn").addEventListener("click", () => {
    if ($("joinGroupCode").value.trim()) loadGroupOrder($("joinGroupCode").value.trim());
  });

  // Voice In / Out (Bonus)
  $("ttsToggle").addEventListener("click", () => {
    state.ttsEnabled = !state.ttsEnabled;
    $("ttsToggle").textContent = state.ttsEnabled ? "🔊 Voice On" : "🔇 Voice Off";
  });

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRec) {
    const rec = new SpeechRec();
    rec.lang = "en-IN";
    rec.interimResults = false;
    $("micBtn").addEventListener("click", () => {
      $("micBtn").classList.add("recording");
      rec.start();
    });
    rec.onresult = (ev) => {
      const transcript = ev.results[0][0].transcript;
      $("micBtn").classList.remove("recording");
      sendChat(transcript);
    };
    rec.onerror = () => $("micBtn").classList.remove("recording");
    rec.onend = () => $("micBtn").classList.remove("recording");
  } else {
    $("micBtn").title = "Speech recognition requires Chrome/Edge";
  }
}

init();
