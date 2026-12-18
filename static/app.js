// Chat page for the medical assistant. Renders the two response shapes of POST /api/v1/chat:
// {"answer": "..."} as a text bubble, and {"action": ...} as cards, chips or a booking card.
// All text is inserted with textContent (never innerHTML), so replies cannot inject markup.
(() => {
  const chat = document.getElementById("chat");
  const form = document.getElementById("composer");
  const input = document.getElementById("input");
  const sendBtn = document.getElementById("send");
  const micBtn = document.getElementById("mic");
  const statusEl = document.getElementById("status");
  const SESSION_KEY = "dms_session_id";

  // Arabic counted noun: 1 → سنة واحدة, 2 → سنتان, 3–10 → سنوات, 11+ → سنة.
  const yearsAr = (n) => {
    if (n === 1) return "سنة واحدة";
    if (n === 2) return "سنتان";
    if (n >= 3 && n <= 10) return `${n} سنوات`;
    return `${n} سنة`;
  };

  const T = {
    en: {
      doctors: "Doctors", choose: "Please choose a doctor:", specialties: "Specialties",
      branches: "Our branches", ready: "Ready to book", bookWith: (n) => `Book with ${n}`,
      book: "Book",
      notFoundBranches: "That place isn't one of our branches. Here is where you can find us:",
      notFoundDoctors: "I couldn't find a doctor by that name. These are the doctors we have:",
      notFoundSpecialties: "Here are the specialties we offer:",
      noDoctors: "No doctors found.", hospital: "Hospital", branch: "Branch",
      specialty: "Specialty", doctor: "Doctor", doctorId: "Doctor ID", years: "years of experience",
      langs: "Languages", days: "Working days", showJson: "Show JSON", hideJson: "Hide JSON",
      specsAt: (b) => `What specializations are available at the ${b} branch?`,
      doctorsOf: (s, b) => (b ? `Who are the ${s} doctors at the ${b} branch?` : `Who are the ${s} doctors?`),
      at: "at",
      and: " and ",
      basedOn: (w) => `Based on “${w}”`,
      basedOnChat: "Based on our conversation",
      doctorsFor: (specs) => `${specs} doctors`,
      inPlace: (p) => ` in ${p}`,
      branchOf: (b) => `${b} branch`,
      noBranchIn: (city, country) => `We have no branch in ${city} — doctors available in ${country}`,
      notHere: (specs, place) => `${specs} is not available in ${place}.`,
      firstContact: (place) => `Internal Medicine in ${place} — a good first visit:`,
      elsewhere: "Available at our other branches:",
      alsoElsewhere: "Also available at other branches:",
      nearest: (spec) => `Nearest ${spec} doctors:`,
      alternativeHere: (spec, place) => `Alternative in ${place}: ${spec}`,
      alsoRelevant: (spec) => `${spec} can also help with these symptoms:`,
      experience: (n) => (n === 1 ? "1 year of experience" : `${n} years of experience`),
      notRanked: "We don't rank our doctors; they are listed with the most experienced first.",
      yes: "Yes", no: "No",
      confirmDoctor: (n, s, b) => `Do you mean ${n} (${s}, ${b})?`,
      confirmCancel: (n, s, b) => `Cancel your booking with ${n} (${s}, ${b})?`,
      cancelled: "Booking cancelled",
      whichBooking: "Which booking would you like to cancel?",
      cancelWith: (n) => `Cancel my booking with ${n}`,
      cancel: "Cancel",
      myBookings: "Your bookings",
      booked: "Booked", cancelledShort: "Cancelled",
      recommended: "Recommended",
      chooseBetween: "Both specialties can help. Choose the one that fits you best:",
      allAt: (p) => `All our doctors${p ? ` in ${p}` : ""}`,
      offeredAt: "Offered at",
    },
    ar: {
      doctors: "الأطباء", choose: "يرجى اختيار الطبيب:", specialties: "التخصصات",
      branches: "فروعنا", ready: "جاهز للحجز", bookWith: (n) => `احجز مع ${n}`,
      book: "احجز",
      notFoundBranches: "هذا المكان ليس من فروعنا. هذه هي الفروع التي تجدنا فيها:",
      notFoundDoctors: "لم أجد طبيبًا بهذا الاسم. هؤلاء هم أطباؤنا:",
      notFoundSpecialties: "هذه هي التخصصات التي نقدمها:",
      noDoctors: "لا يوجد أطباء.", hospital: "المستشفى", branch: "الفرع",
      specialty: "التخصص", doctor: "الطبيب", doctorId: "رقم الطبيب", years: "سنوات خبرة",
      langs: "اللغات", days: "أيام العمل", showJson: "عرض JSON", hideJson: "إخفاء JSON",
      specsAt: (b) => `ما التخصصات المتاحة في فرع ${b}؟`,
      doctorsOf: (s, b) => (b ? `من هم أطباء ${s} في فرع ${b}؟` : `من هم أطباء ${s}؟`),
      at: "في",
      and: " و",
      basedOn: (w) => `بناءً على «${w}»`,
      basedOnChat: "بناءً على محادثتنا",
      doctorsFor: (specs) => `أطباء ${specs}`,
      inPlace: (p) => ` في ${p}`,
      branchOf: (b) => `فرع ${b}`,
      noBranchIn: (city, country) => `لا يوجد فرع في ${city} — الأطباء المتاحون في ${country}`,
      notHere: (specs, place) => `لا يتوفر تخصص ${specs} في ${place}.`,
      firstContact: (place) => `طبيب الباطنة في ${place} كزيارة أولى:`,
      elsewhere: "متاح في فروعنا الأخرى:",
      alsoElsewhere: "متاح أيضًا في فروع أخرى:",
      nearest: (spec) => `أقرب أطباء ${spec}:`,
      alternativeHere: (spec, place) => `بديل متاح في ${place}: ${spec}`,
      alsoRelevant: (spec) => `يمكن لطبيب ${spec} أيضًا المساعدة في هذه الأعراض:`,
      experience: (n) => `خبرة ${yearsAr(n)}`,
      notRanked: "لا نقوم بترتيب أطبائنا حسب الأفضلية؛ يظهرون هنا من الأكثر خبرة.",
      yes: "نعم", no: "لا",
      confirmDoctor: (n, s, b) => `هل تقصد ${n} (${s}، ${b})؟`,
      confirmCancel: (n, s, b) => `هل تريد إلغاء حجزك مع ${n} (${s}، ${b})؟`,
      cancelled: "تم إلغاء الحجز",
      whichBooking: "أي حجز تريد إلغاءه؟",
      cancelWith: (n) => `ألغِ حجزي مع ${n}`,
      cancel: "إلغاء",
      myBookings: "حجوزاتك",
      booked: "محجوز", cancelledShort: "ملغى",
      recommended: "الأنسب لك",
      chooseBetween: "يمكن للتخصصين المساعدة. اختر الأنسب لحالتك:",
      allAt: (p) => `جميع أطبائنا${p ? ` في ${p}` : ""}`,
      offeredAt: "متاح في",
    },
  };

  let lang = "en"; // language of the last user message; picks card labels
  let busy = false;

  // --- session ------------------------------------------------------------------------
  const newId = () => (crypto.randomUUID ? crypto.randomUUID() : `s-${Date.now()}-${Math.random().toString(16).slice(2)}`);
  let sessionId = localStorage.getItem(SESSION_KEY) || newId();
  localStorage.setItem(SESSION_KEY, sessionId);

  const isArabic = (text) => {
    const letters = text.match(/\p{L}/gu) || [];
    const arabic = text.match(/[؀-ۿ]/g) || [];
    return letters.length > 0 && arabic.length / letters.length >= 0.3;
  };

  // --- DOM helpers --------------------------------------------------------------------
  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function addMessage(role) {
    const msg = el("div", `msg ${role}`);
    chat.appendChild(msg);
    return msg;
  }

  function scrollDown() {
    chat.scrollTop = chat.scrollHeight;
  }

  function bubble(text, extraCls = "") {
    const b = el("div", `bubble ${extraCls}`.trim(), text);
    b.dir = "auto";
    return b;
  }

  function jsonToggle(msg, data) {
    const t = T[lang];
    const pre = el("pre", "json", JSON.stringify(data, null, 2));
    const btn = el("button", "json-toggle", `{ } ${t.showJson}`);
    btn.type = "button";
    btn.addEventListener("click", () => {
      const open = pre.classList.toggle("open");
      btn.textContent = `{ } ${open ? t.hideJson : t.showJson}`;
    });
    msg.append(btn, pre);
  }

  // --- renderers ----------------------------------------------------------------------
  const pick = (en, ar) => (lang === "ar" && ar ? ar : en);

  function doctorCards(doctors, clickable = true) {
    const t = T[lang];
    const grid = el("div", "cards");
    for (const d of doctors) {
      const card = el(clickable ? "button" : "div", "card");
      if (clickable) {
        card.type = "button";
        card.addEventListener("click", () => send(t.bookWith(pick(d.name, d.name_ar)), { doctor_id: d.doctor_id }));
      }
      card.append(el("div", "name", d.name), el("div", "name-ar", d.name_ar));
      card.lastChild.dir = "rtl";
      const meta = [pick(d.specialty, d.specialty_ar), pick(d.branch, d.branch_ar)].filter(Boolean);
      if (meta.length) card.append(el("div", "meta", meta.join(" · ")));
      if (d.years_experience) card.append(el("div", "meta experience", t.experience(d.years_experience)));
      if (clickable) card.append(el("div", "cta", `${t.book} →`));
      grid.appendChild(card);
    }
    return grid;
  }

  // Cards grouped by country, then branch, keeping the server's order (primary specialty
  // first within a branch, same country first among alternatives).
  function groupedDoctorCards(doctors) {
    const box = el("div", "groups");
    const countries = new Set(doctors.map((d) => d.country || ""));
    let country = null;
    let branch = null;
    let grid = null;
    for (const d of doctors) {
      if (countries.size > 1 && d.country !== country) {
        country = d.country;
        branch = null;
        box.appendChild(el("div", "group-country", pick(d.country, d.country_ar)));
      }
      if (d.branch_id !== branch) {
        branch = d.branch_id;
        box.appendChild(el("div", "group-branch", T[lang].branchOf(pick(d.branch, d.branch_ar))));
        grid = doctorCards([], true);
        box.appendChild(grid);
      }
      grid.appendChild(doctorCards([d], true).firstChild);
    }
    return box;
  }

  // The recommended (primary) specialty; the second one is shown as a labelled alternative.
  function specialtyNames(data) {
    const first = data.specialty ? { name: data.specialty, name_ar: data.specialty_ar } : data.specialties?.[0];
    return first ? pick(first.name, first.name_ar) : "";
  }

  function alternativeSection(msg, data, heading) {
    if (!data.alternative_doctors?.length) return;
    const alt = data.alternative_specialty;
    msg.appendChild(bubble(heading(alt ? pick(alt.name, alt.name_ar) : ""), "alternative"));
    if (alt) msg.appendChild(specialtyHint(alt));
    msg.appendChild(groupedDoctorCards(data.alternative_doctors));
  }

  // "When to choose" line under a group, with a badge on the recommended one.
  function specialtyHint(spec) {
    const line = el("div", "hint");
    line.dir = "auto";
    if (spec.recommended) line.appendChild(el("span", "badge", T[lang].recommended));
    const hint = pick(spec.hint, spec.hint_ar);
    if (hint) line.appendChild(el("span", null, hint));
    return line;
  }

  // Two specialties fit (cough → chest, ENT): both groups, each with its hint.
  function twoGroups(msg, data, lead) {
    const t = T[lang];
    const [first, second] = data.specialties;
    const place = placeName(data);
    if (lead) msg.appendChild(title(lead));
    msg.appendChild(bubble(t.chooseBetween, "note"));
    if (data.sorted_by) msg.appendChild(bubble(t.notRanked, "note"));
    for (const [spec, doctors] of [[first, data.doctors], [second, data.alternative_doctors]]) {
      if (!doctors?.length) continue;
      const head = t.doctorsFor(pick(spec.name, spec.name_ar)) + (place ? t.inPlace(place) : "");
      msg.appendChild(title(head));
      msg.appendChild(specialtyHint(spec));
      msg.appendChild(groupedDoctorCards(doctors));
    }
  }

  // Every doctor at a place: one collapsible section per branch, then per specialty.
  function allDoctors(msg, data) {
    const t = T[lang];
    msg.appendChild(title(t.allAt(placeName(data))));
    const byBranch = new Map();
    for (const d of data.doctors) {
      if (!byBranch.has(d.branch_id)) byBranch.set(d.branch_id, []);
      byBranch.get(d.branch_id).push(d);
    }
    const many = byBranch.size > 1;
    for (const doctors of byBranch.values()) {
      const branch = el("details", "branch-group");
      branch.open = !many;
      branch.appendChild(el("summary", null, `${t.branchOf(pick(doctors[0].branch, doctors[0].branch_ar))} (${doctors.length})`));
      const bySpec = new Map();
      for (const d of doctors) {
        if (!bySpec.has(d.specialty_id)) bySpec.set(d.specialty_id, []);
        bySpec.get(d.specialty_id).push(d);
      }
      for (const docs of bySpec.values()) {
        const spec = el("details", "specialty-group");
        spec.appendChild(el("summary", null, `${pick(docs[0].specialty, docs[0].specialty_ar)} (${docs.length})`));
        spec.appendChild(doctorCards(docs));
        branch.appendChild(spec);
      }
      msg.appendChild(branch);
    }
  }

  function placeName(data) {
    if (data.no_branch_in_city) return pick(data.city, data.city_ar);
    if (data.location_scope === "country") return pick(data.country, data.country_ar);
    if (data.branch) return T[lang].branchOf(pick(data.branch, data.branch_ar));
    return null;
  }

  // "بناءً على «كحة»: أطباء الأمراض الصدرية والأنف والأذن والحنجرة في مصر"
  function doctorsHeader(data, lead) {
    const t = T[lang];
    const why = data.match_source === "symptoms" && data.symptoms
      ? t.basedOn(data.symptoms)
      : data.match_source === "context" ? t.basedOnChat : null;
    const specs = specialtyNames(data);
    const place = placeName(data);
    let text = specs ? t.doctorsFor(specs) : t.doctors;
    if (place) text += t.inPlace(place);
    if (why) text = `${why}: ${text}`;
    return lead ? `${text} — ${lead.replace(/[:：]\s*$/, "")}` : text;
  }

  function renderDoctorResult(msg, data, lead) {
    const t = T[lang];
    if (data.no_branch_in_city) {
      msg.appendChild(bubble(t.noBranchIn(pick(data.city, data.city_ar), pick(data.country, data.country_ar)), "not-found"));
    }
    if (data.status === "not_available_here") {
      // Order matches the server's numbering: nearest primary, alternative here, first contact.
      const place = data.no_branch_in_city ? pick(data.country, data.country_ar) : placeName(data);
      const spec = specialtyNames(data);
      msg.appendChild(bubble(t.notHere(spec, place), "not-found"));
      if (data.sorted_by) msg.appendChild(bubble(t.notRanked, "note"));
      if (data.available_doctors?.length) {
        msg.appendChild(title(t.nearest(spec)));
        msg.appendChild(groupedDoctorCards(data.available_doctors));
      }
      alternativeSection(msg, data, (alt) => t.alternativeHere(alt, place));
      if (data.first_contact_doctors?.length) {
        msg.appendChild(title(t.firstContact(place)));
        msg.appendChild(groupedDoctorCards(data.first_contact_doctors));
      }
      return;
    }
    if (data.specialties?.length === 2 && data.alternative_doctors?.length) {
      twoGroups(msg, data, lead);
      return;
    }
    msg.appendChild(title(doctorsHeader(data, lead)));
    if (data.sorted_by) msg.appendChild(bubble(t.notRanked, "note"));
    msg.appendChild(data.doctors?.length ? groupedDoctorCards(data.doctors) : bubble(t.noDoctors));
    alternativeSection(msg, data, t.alsoRelevant);
  }

  function chips(items, label, message) {
    const box = el("div", "chips");
    for (const item of items) {
      const chip = el("button", "chip", label(item));
      chip.type = "button";
      chip.addEventListener("click", () => send(message(item)));
      box.appendChild(chip);
    }
    return box;
  }

  function specialtyChips(specs, branchName) {
    const t = T[lang];
    return chips(specs, (s) => pick(s.name, s.name_ar), (s) => t.doctorsOf(pick(s.name, s.name_ar), branchName));
  }

  function branchChips(branches, specialtyName) {
    const t = T[lang];
    return chips(
      branches,
      (b) => pick(b.branch, b.branch_ar),
      (b) => (specialtyName ? t.doctorsOf(specialtyName, pick(b.branch, b.branch_ar)) : t.specsAt(pick(b.branch, b.branch_ar))),
    );
  }

  function title(text) {
    return bubble(text);
  }

  // A plain request ("cardiologists at the Riyadh branch"): no explanation needed.
  const isPlain = (data) =>
    !data.match_source && !data.location_scope && !data.available_doctors &&
    !data.alternative_doctors && !data.sorted_by;

  function renderAction(msg, data) {
    const t = T[lang];
    msg.classList.add("wide");
    const branch = pick(data.branch, data.branch_ar);
    const specialty = pick(data.specialty, data.specialty_ar);
    const where = [specialty, branch].filter(Boolean).join(" · ");

    if (data.status === "not_available_here") {
      renderDoctorResult(msg, data);
      return;
    }
    if (data.status === "not_found") {
      const lead = data.available_branches?.length ? t.notFoundBranches
        : data.available_doctors?.length ? t.notFoundDoctors : t.notFoundSpecialties;
      msg.appendChild(bubble(lead, "not-found"));
      if (data.available_doctors?.length) msg.appendChild(doctorCards(data.available_doctors));
      if (data.available_specializations?.length) msg.appendChild(specialtyChips(data.available_specializations, branch));
      if (data.available_branches?.length) msg.appendChild(branchChips(data.available_branches, specialty));
      return;
    }
    switch (data.action) {
      case "list_doctors":
        if (data.scope === "all" || (isPlain(data) && new Set(data.doctors.map((d) => d.specialty_id)).size > 3)) {
          allDoctors(msg, data);
          return;
        }
        if (isPlain(data)) {
          msg.appendChild(title(`${t.doctors}${where ? ` — ${where}` : ""}`));
          msg.appendChild(data.doctors.length ? groupedDoctorCards(data.doctors) : bubble(t.noDoctors));
          return;
        }
        renderDoctorResult(msg, data);
        return;
      case "select_doctor":
        if (isPlain(data)) {
          msg.appendChild(title(`${t.choose}${where ? ` (${where})` : ""}`));
          msg.appendChild(groupedDoctorCards(data.doctors));
          return;
        }
        renderDoctorResult(msg, data, t.choose);
        return;
      case "list_specializations": {
        const items = data.specialization_ids.map((id, i) => ({
          specialty_id: id, name: data.specializations[i], name_ar: data.specializations_ar[i],
        }));
        msg.appendChild(title(`${t.specialties}${branch ? ` — ${branch}` : ""}`));
        if (!data.specialization_branches) {
          msg.appendChild(specialtyChips(items, branch));
          return;
        }
        const list = el("div", "spec-list");
        for (const s of data.specialization_branches) {
          const row = el("div", "spec-row");
          row.appendChild(specialtyChips([s], null));
          row.appendChild(el("div", "meta", `${t.offeredAt}: ${(lang === "ar" ? s.branches_ar : s.branches).join(lang === "ar" ? "، " : ", ")}`));
          list.appendChild(row);
        }
        msg.appendChild(list);
        return;
      }
      case "confirm_doctor":
        msg.appendChild(bubble(t.confirmDoctor(
          pick(data.doctor_name, data.doctor_name_ar), pick(data.specialty, data.specialty_ar), pick(data.branch, data.branch_ar),
        )));
        msg.appendChild(yesNo());
        return;
      case "cancel_appointment":
        renderCancel(msg, data);
        return;
      case "list_appointments":
        msg.appendChild(title(t.myBookings));
        msg.appendChild(appointmentList(data.appointments, true));
        return;
      case "list_branches":
        msg.appendChild(title(`${t.branches}${specialty ? ` — ${specialty}` : ""}`));
        msg.appendChild(branchChips(data.branches, specialty));
        return;
      case "book_appointment":
        msg.appendChild(bookingCard(data));
        return;
      case "doctor_profile":
        msg.appendChild(profileCard(data));
        return;
      default:
        msg.appendChild(bubble(data.action));
    }
  }

  // Yes / No buttons for a confirm question; they send the word, then lock.
  function yesNo() {
    const t = T[lang];
    const box = el("div", "chips");
    for (const word of [t.yes, t.no]) {
      const b = el("button", "chip", word);
      b.type = "button";
      b.addEventListener("click", () => {
        box.querySelectorAll("button").forEach((x) => { x.disabled = true; });
        send(word);
      });
      box.appendChild(b);
    }
    return box;
  }

  function appointmentList(items, cancellable) {
    const t = T[lang];
    const box = el("div", "appointments");
    for (const a of items) {
      const row = el("div", `appointment ${a.status}`);
      row.dir = "auto";
      const name = pick(a.doctor_name, a.doctor_name_ar);
      row.appendChild(el("div", "name", name));
      row.appendChild(el("div", "meta", `${pick(a.specialty, a.specialty_ar)} · ${pick(a.branch, a.branch_ar)}`));
      row.appendChild(el("span", "badge", a.status === "booked" ? t.booked : t.cancelledShort));
      if (cancellable && a.status === "booked") {
        const b = el("button", "chip", t.cancel);
        b.type = "button";
        b.addEventListener("click", () => send(t.cancelWith(name), { appointment_id: a.appointment_id }));
        row.appendChild(b);
      }
      box.appendChild(row);
    }
    return box;
  }

  function renderCancel(msg, data) {
    const t = T[lang];
    const a = data.appointment;
    if (data.status === "needs_selection") {
      msg.appendChild(title(t.whichBooking));
      msg.appendChild(appointmentList(data.appointments, true));
      return;
    }
    const args = [pick(a.doctor_name, a.doctor_name_ar), pick(a.specialty, a.specialty_ar), pick(a.branch, a.branch_ar)];
    if (data.status === "needs_confirmation") {
      msg.appendChild(bubble(t.confirmCancel(...args)));
      msg.appendChild(yesNo());
      return;
    }
    const card = el("div", "booking cancelled");
    card.dir = "auto";
    card.appendChild(el("h3", null, `✕ ${t.cancelled}`));
    const dl = el("dl");
    rows(dl, [[t.doctor, args[0]], [t.specialty, args[1]], [t.branch, args[2]]]);
    card.appendChild(dl);
    msg.appendChild(card);
  }

  function rows(dl, pairs) {
    for (const [k, v] of pairs) {
      if (v === undefined || v === null || v === "") continue;
      dl.append(el("dt", null, k), el("dd", null, v));
    }
  }

  function bookingCard(d) {
    const t = T[lang];
    const card = el("div", "booking");
    card.dir = "auto";
    card.appendChild(el("h3", null, `✓ ${t.ready}`));
    const dl = el("dl");
    rows(dl, [
      [t.hospital, pick(d.hospital, d.hospital_ar)],
      [t.branch, pick(d.branch, d.branch_ar)],
      [t.specialty, pick(d.specialty, d.specialty_ar)],
      [t.doctor, pick(d.doctor_name, d.doctor_name_ar)],
      [t.doctorId, d.doctor_id],
    ]);
    card.appendChild(dl);
    return card;
  }

  function profileCard(d) {
    const t = T[lang];
    const card = el("div", "booking");
    card.dir = "auto";
    card.appendChild(el("h3", null, pick(d.doctor_name, d.doctor_name_ar)));
    const dl = el("dl");
    rows(dl, [
      [t.specialty, pick(d.specialty, d.specialty_ar)],
      [t.branch, pick(d.branch, d.branch_ar)],
      ["", d.years_experience ? t.experience(d.years_experience) : null],
      [t.langs, d.languages?.join(", ")],
      [t.days, d.working_days?.join(", ")],
    ]);
    card.appendChild(dl);
    const book = el("button", "chip", t.bookWith(pick(d.doctor_name, d.doctor_name_ar)));
    book.type = "button";
    book.style.marginTop = "10px";
    book.addEventListener("click", () => send(t.bookWith(pick(d.doctor_name, d.doctor_name_ar)), { doctor_id: d.doctor_id }));
    card.appendChild(book);
    return card;
  }

  function renderReply(data) {
    const msg = addMessage("bot");
    if ("answer" in data) msg.appendChild(bubble(data.answer));
    else if ("action" in data) renderAction(msg, data);
    else msg.appendChild(bubble(data.error?.message || "Unexpected response."));
    jsonToggle(msg, data);
    scrollDown();
  }

  // --- sending ------------------------------------------------------------------------
  function setBusy(value) {
    busy = value;
    sendBtn.disabled = value;
    micBtn.disabled = value && !recorder;
  }

  // `extra`: a click's IDs ({doctor_id} for a card, {appointment_id} for a booking).
  async function send(text, extra = {}) {
    text = (text || "").trim();
    if (!text || busy) return;
    lang = isArabic(text) ? "ar" : "en";
    const userMsg = addMessage("user");
    userMsg.appendChild(bubble(text));
    input.value = "";
    const typing = addMessage("bot");
    typing.appendChild(bubble(lang === "ar" ? "يكتب…" : "Typing…", "typing"));
    scrollDown();
    setBusy(true);
    try {
      const resp = await fetch("/api/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: text, ...extra }),
      });
      const data = await resp.json();
      typing.remove();
      renderReply(data);
    } catch (err) {
      typing.remove();
      renderReply({ error: { message: `Connection failed: ${err.message}` } });
    } finally {
      setBusy(false);
      input.focus();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    send(input.value);
  });

  document.getElementById("new-chat").addEventListener("click", async () => {
    try {
      await fetch(`/api/v1/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
    } catch (_) { /* a new session works either way */ }
    sessionId = newId();
    localStorage.setItem(SESSION_KEY, sessionId);
    [...chat.children].slice(1).forEach((n) => n.remove());
    statusEl.textContent = "";
    input.focus();
  });

  // --- voice --------------------------------------------------------------------------
  let recorder = null;
  let chunks = [];
  let autoSend = true;

  const MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  const EXT = { "audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a" };

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      statusEl.textContent = "Voice input is not supported in this browser.";
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = MIME_TYPES.find((m) => MediaRecorder.isTypeSupported(m)) || "";
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    chunks = [];
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const type = (recorder.mimeType || mimeType || "audio/webm").split(";")[0];
      recorder = null;
      micBtn.classList.remove("recording");
      await transcribe(new Blob(chunks, { type }), EXT[type] || "webm");
    };
    recorder.start();
    micBtn.classList.add("recording");
    statusEl.textContent = "Recording… tap the mic again to stop. / جارٍ التسجيل… اضغط مرة أخرى للإيقاف.";
  }

  async function transcribe(blob, ext) {
    statusEl.textContent = "Transcribing… / جارٍ تحويل الصوت إلى نص…";
    setBusy(true);
    try {
      const body = new FormData();
      body.append("file", blob, `voice.${ext}`);
      body.append("session_id", sessionId);
      const resp = await fetch("/api/v1/voice/transcribe", { method: "POST", body });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error?.message || `HTTP ${resp.status}`);
      statusEl.textContent = "";
      setBusy(false);
      if (!data.transcribed_text) {
        statusEl.textContent = "I couldn't hear anything. Please try again. / لم أتمكن من سماع شيء، حاول مرة أخرى.";
        return;
      }
      input.value = data.transcribed_text;
      if (autoSend) send(data.transcribed_text);
      else input.focus();
    } catch (err) {
      setBusy(false);
      statusEl.textContent = `Voice input failed: ${err.message}`;
    }
  }

  micBtn.addEventListener("click", async () => {
    if (recorder) {
      recorder.stop();
      return;
    }
    try {
      await startRecording();
    } catch (err) {
      statusEl.textContent = `Microphone unavailable: ${err.message}`;
    }
  });

  // --- startup ------------------------------------------------------------------------
  fetch("/api/v1/hospital").then((r) => (r.ok ? r.json() : null)).then((h) => {
    if (!h) return;
    document.getElementById("hospital-name").textContent = h.name_en;
    document.getElementById("hospital-name-ar").textContent = h.name_ar;
    document.title = `${h.name_en} — Medical Assistant`;
  }).catch(() => {});
  fetch("/api/v1/voice/config").then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (c) autoSend = c.auto_send_transcript;
  }).catch(() => {});
  input.focus();
})();
