/*! Nisba tracker. First-party, no third-party cookies, nothing is stored or sent without consent.
 *
 *   <script async src="https://your-api/api/t.js" data-key="nb_pub_..."></script>
 *
 *   nisba("consent", true)                        with data-consent="wait": start after the banner
 *   nisba("identify", { email, phone, customerId })  hashed on the server with the shop's own key
 *   nisba("order", { id, value, currency })       on the thank-you page
 */
(function (win, doc) {
  "use strict";
  var script = doc.currentScript;
  if (!script || win.__nisba) return;
  win.__nisba = true;
  var key = script.getAttribute("data-key");
  var region = script.getAttribute("data-region") || undefined;
  var endpoint = new URL("collect", script.src).href;
  var waiting = script.getAttribute("data-consent") === "wait";
  var refused = win.navigator.globalPrivacyControl === true;
  var early = (win.nisba && win.nisba.q) || [];
  var IDLE = 30 * 60 * 1000;
  var buffer = [];
  var timer = 0;

  function read(name) {
    try { return win.localStorage.getItem(name); } catch (e) { return null; }
  }
  function write(name, value) {
    try {
      if (value === null) win.localStorage.removeItem(name);
      else win.localStorage.setItem(name, value);
    } catch (e) { /* private mode: the visit still counts, the next one looks new */ }
  }
  function random() {
    var bytes = win.crypto.getRandomValues(new Uint8Array(16));
    return Array.prototype.map.call(bytes, function (b) {
      return ("0" + b.toString(16)).slice(-2);
    }).join("");
  }
  var memory = {};
  function device() {
    memory.device = read("nb_d") || memory.device || random();
    write("nb_d", memory.device);
    return memory.device;
  }

  // A visit ends after 30 quiet minutes, or when somebody arrives through another campaign.
  function session() {
    var now = Date.now();
    var saved = null;
    try { saved = JSON.parse(read("nb_s") || "null") || memory.session; } catch (e) { /* damaged */ }
    var tagged = /[?&](utm_|gclid|gbraid|wbraid|ttclid|sccid|fbclid|msclkid)/i.test(win.location.search);
    var fresh = !saved || now - saved.seen > IDLE || (tagged && saved.search !== win.location.search);
    if (fresh) {
      saved = {
        id: random(), at: now, pages: 0, engaged: false, search: tagged ? win.location.search : "",
        url: win.location.href, referrer: doc.referrer
      };
    }
    saved.seen = now;
    memory.session = saved;
    write("nb_s", JSON.stringify(saved));
    return { data: saved, fresh: fresh };
  }

  function flush() {
    win.clearTimeout(timer);
    timer = 0;
    if (!buffer.length) return;
    var body = JSON.stringify({ key: key, sentAt: Date.now(), events: buffer.splice(0, 50) });
    // text/plain needs no preflight request. A beacon survives the page being closed.
    var sent = win.navigator.sendBeacon && win.navigator.sendBeacon(endpoint, body);
    if (!sent) {
      win.fetch(endpoint, { method: "POST", body: body, keepalive: true, mode: "no-cors" })
        .catch(function () {});
    }
  }
  function send(event, now) {
    event.id = random();
    buffer.push(event);
    if (now) flush();
    else if (!timer) timer = win.setTimeout(flush, 400);
  }
  function visit(s) {
    send({
      type: "visit", at: s.at, device: device(), session: s.id, url: s.url, referrer: s.referrer,
      form: win.innerWidth < 768 ? "mobile" : "desktop", engaged: s.engaged, region: region
    });
  }
  function engage() {
    if (waiting || refused) return;
    var s = session().data;
    if (s.engaged) return;
    s.engaged = true;
    write("nb_s", JSON.stringify(s));
    visit(s);
  }
  function page() {
    if (waiting || refused) return;
    var s = session();
    s.data.pages += 1;
    write("nb_s", JSON.stringify(s.data));
    if (s.fresh) visit(s.data);
    if (s.data.pages > 1) engage();
  }

  var commands = {
    page: page,
    consent: function (yes) {
      refused = !yes;
      if (!yes) { write("nb_d", null); write("nb_s", null); memory = {}; buffer = []; return; }
      if (waiting) { waiting = false; page(); }
    },
    identify: function (who) {
      if (waiting || refused || !who) return;
      session();
      send({
        type: "identify", at: Date.now(), device: device(),
        email: who.email, phone: who.phone, customerId: who.customerId
      }, true);
    },
    order: function (order) {
      if (waiting || refused || !order) return;
      session();
      send({
        type: "order", at: Date.now(), device: device(), region: region,
        email: order.email, phone: order.phone, customerId: order.customerId,
        order: { id: String(order.id), value: String(order.value), currency: order.currency }
      }, true);
    }
  };
  win.nisba = function (name) {
    if (commands[name]) commands[name].apply(null, Array.prototype.slice.call(arguments, 1));
  };

  page();
  early.forEach(function (args) { win.nisba.apply(null, args); });
  win.setTimeout(function () { if (doc.visibilityState === "visible") engage(); }, 15000);
  doc.addEventListener("visibilitychange", function () {
    if (doc.visibilityState === "hidden") flush();
  });
})(window, document);
