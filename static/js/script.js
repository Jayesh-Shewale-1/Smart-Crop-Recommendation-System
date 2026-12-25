/* ============================================================================
   AgriSense AI — Smart Crop Recommendation System
   Client-side interactivity & progressive validation
   ============================================================================ */

document.addEventListener("DOMContentLoaded", () => {
  // 1. Mobile navigation toggle
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });
  }

  // 2. Dismissible alert banners
  document.querySelectorAll(".alert-close").forEach((btn) => {
    btn.addEventListener("click", () => {
      const alertEl = btn.closest(".alert");
      if (alertEl) alertEl.remove();
    });
  });

  // 3. Quick sample presets on the recommendation form
  const form = document.getElementById("recommendForm");
  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (!form) return;
      try {
        const values = JSON.parse(chip.dataset.values || "{}");
        Object.entries(values).forEach(([key, val]) => {
          const input = form.querySelector(`[name="${key}"]`);
          if (input) {
            input.value = val;
            input.classList.remove("is-invalid");
            const errEl = document.getElementById(`err-${key}`);
            if (errEl) errEl.textContent = "";
          }
        });
      } catch (err) {
        console.error("Failed to apply preset values:", err);
      }
    });
  });

  // 4. Clean form reset button
  const resetBtn = document.getElementById("resetFormBtn");
  if (resetBtn && form) {
    resetBtn.addEventListener("click", () => {
      form.querySelectorAll("input").forEach((input) => {
        input.value = "";
        input.classList.remove("is-invalid");
      });
      form.querySelectorAll(".form-error").forEach((el) => {
        el.textContent = "";
      });
      const firstInput = form.querySelector("input");
      if (firstInput) firstInput.focus();
    });
  }

  // 5. Client-side validation for the crop recommendation form
  if (form) {
    form.addEventListener("submit", (event) => {
      let isValid = true;
      form.querySelectorAll("input[type='number']").forEach((input) => {
        const raw = input.value.trim();
        const errEl = document.getElementById(`err-${input.name}`);
        const min = parseFloat(input.min);
        const max = parseFloat(input.max);
        let msg = "";

        if (raw === "") {
          msg = "This field is required.";
        } else {
          const num = Number(raw);
          if (!Number.isFinite(num)) {
            msg = "Please enter a valid number.";
          } else if (Number.isFinite(min) && num < min) {
            msg = `Value must be at least ${min}.`;
          } else if (Number.isFinite(max) && num > max) {
            msg = `Value must be no more than ${max}.`;
          }
        }

        if (msg) {
          isValid = false;
          input.classList.add("is-invalid");
          if (errEl) errEl.textContent = msg;
        } else {
          input.classList.remove("is-invalid");
          if (errEl) errEl.textContent = "";
        }
      });

      if (!isValid) {
        event.preventDefault();
        const firstInvalid = form.querySelector(".is-invalid");
        if (firstInvalid) firstInvalid.focus();
      } else {
        const submitBtn = document.getElementById("predictBtn");
        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.innerHTML = "Analyzing Soil Profile…";
        }
      }
    });
  }

  // 6. Crop encyclopedia search & category filters
  const cropSearch = document.getElementById("cropSearch");
  const filterBtns = document.querySelectorAll(".filter-btn");
  const cropCards = document.querySelectorAll(".crop-card");
  const emptyState = document.getElementById("cropEmptyState");

  if (cropCards.length > 0) {
    let activeCategory = "all";

    const filterCrops = () => {
      const query = (cropSearch ? cropSearch.value : "").trim().toLowerCase();
      let visibleCount = 0;

      cropCards.forEach((card) => {
        const name = (card.dataset.name || "").toLowerCase();
        const category = card.dataset.category || "";
        const season = (card.dataset.season || "").toLowerCase();
        const matchesCat = activeCategory === "all" || category === activeCategory;
        const matchesQuery =
          !query ||
          name.includes(query) ||
          category.toLowerCase().includes(query) ||
          season.includes(query);

        if (matchesCat && matchesQuery) {
          card.classList.remove("hidden");
          visibleCount += 1;
        } else {
          card.classList.add("hidden");
        }
      });

      if (emptyState) {
        emptyState.classList.toggle("hidden", visibleCount > 0);
      }
    };

    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        filterBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeCategory = btn.dataset.category || "all";
        filterCrops();
      });
    });

    if (cropSearch) {
      cropSearch.addEventListener("input", filterCrops);
    }
  }

  // 7. Accordion for viva Q&A on About page
  document.querySelectorAll(".accordion-trigger").forEach((trigger) => {
    trigger.addEventListener("click", () => {
      const item = trigger.closest(".accordion-item");
      const panel = item ? item.querySelector(".accordion-panel") : null;
      if (!item || !panel) return;

      const isOpen = item.classList.contains("open");
      if (isOpen) {
        item.classList.remove("open");
        panel.style.maxHeight = null;
      } else {
        item.classList.add("open");
        panel.style.maxHeight = panel.scrollHeight + 24 + "px";
      }
    });
  });

  // 8. Client-side validation for contact form
  const contactForm = document.getElementById("contactForm");
  if (contactForm) {
    contactForm.addEventListener("submit", (event) => {
      const nameInput = contactForm.querySelector("[name='name']");
      const emailInput = contactForm.querySelector("[name='email']");
      const subjectInput = contactForm.querySelector("[name='subject']");
      const messageInput = contactForm.querySelector("[name='message']");
      const emailRe = /^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$/;
      let ok = true;

      const setErr = (input, id, msg) => {
        const el = document.getElementById(id);
        if (msg) {
          ok = false;
          input.classList.add("is-invalid");
          if (el) el.textContent = msg;
        } else {
          input.classList.remove("is-invalid");
          if (el) el.textContent = "";
        }
      };

      setErr(nameInput, "err-name", nameInput.value.trim().length < 2 ? "Please enter your name." : "");
      setErr(emailInput, "err-email", !emailRe.test(emailInput.value.trim()) ? "Please enter a valid email address." : "");
      setErr(subjectInput, "err-subject", subjectInput.value.trim().length < 3 ? "Subject must be at least 3 characters." : "");
      setErr(messageInput, "err-message", messageInput.value.trim().length < 10 ? "Message must be at least 10 characters." : "");

      if (!ok) event.preventDefault();
    });
  }

  // 9. Animate confidence progress bars smoothly on load
  document.querySelectorAll(".progress-fill[data-width]").forEach((bar) => {
    const target = bar.dataset.width || "0%";
    bar.style.width = "0%";
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        bar.style.width = target;
      });
    });
  });
});
