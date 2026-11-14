// Base URL for API calls (uses relative "/api" when served by Django on port 8000,
// or falls back to http://127.0.0.1:8000/api if opened via another local port)
const API_BASE =
    window.location.port === "8000" ? "/api" : "http://127.0.0.1:8000/api";

// Human-readable maps matching the 12 cognate languages and 20 semantic domains in LexiconWord
const LANGUAGE_LABELS = {
    pl: "Polish",
    es: "Spanish",
    fr: "French",
    de: "German",
    it: "Italian",
    pt: "Portuguese",
    nl: "Dutch",
    sv: "Swedish",
    uk: "Ukrainian",
    ru: "Russian",
    cs: "Czech",
    tr: "Turkish",
};

const DOMAIN_LABELS = {
    dom_it_cs: "IT & CS",
    dom_finance_econ: "Finance & Econ",
    dom_business_mgmt: "Business & Mgmt",
    dom_medicine_health: "Medicine & Health",
    dom_biology_nature: "Biology & Nature",
    dom_physics_engineering: "Physics & Eng",
    dom_chemistry: "Chemistry",
    dom_mathematics: "Mathematics",
    dom_law_politics: "Law & Politics",
    dom_history_war: "History & Warfare",
    dom_psychology_soc: "Psychology & Soc",
    dom_philosophy_rel: "Philosophy & Rel",
    dom_literature_arts: "Literature & Arts",
    dom_music_film: "Music & Film",
    dom_scifi_fantasy: "Sci-Fi & Fantasy",
    dom_travel_geog: "Travel & Geography",
    dom_food_culinary: "Food & Culinary",
    dom_sports_fitness: "Sports & Fitness",
    dom_environment: "Environment",
    dom_education_ling: "Education & Ling",
};

// DOM Elements
const views = document.querySelectorAll(".view");
const navGuest = document.getElementById("nav-guest");
const navUser = document.getElementById("nav-user");
const navUserEmail = document.getElementById("nav-user-email");
const profileSummary = document.getElementById("profile-summary");
const alertBox = document.getElementById("alert-box");

const loginForm = document.getElementById("login-form");
const registerForm = document.getElementById("register-form");
const logoutBtn = document.getElementById("logout-btn");
const brandLink = document.getElementById("brand-link");
const analyzePlaceholderBtn = document.getElementById("analyze-placeholder-btn");

// ---------------------------------------------------------------------------
// 1. View Navigation & Alert Helpers
// ---------------------------------------------------------------------------

function showView(viewId) {
    views.forEach((section) => {
        section.classList.toggle("hidden", section.id !== viewId);
    });
    hideAlert();
}

function showAlert(message, type = "error") {
    alertBox.textContent = message;
    alertBox.className = `alert alert-${type}`;
    alertBox.classList.remove("hidden");
}

function hideAlert() {
    alertBox.classList.add("hidden");
    alertBox.textContent = "";
}

// Attach click listeners to any button/link with a [data-target] attribute
document.querySelectorAll("[data-target]").forEach((element) => {
    element.addEventListener("click", (event) => {
        event.preventDefault();
        const targetView = element.getAttribute("data-target");
        showView(targetView);
    });
});

brandLink.addEventListener("click", (event) => {
    event.preventDefault();
    showView("view-home");
});

// ---------------------------------------------------------------------------
// 2. Token Storage Helpers (localStorage)
// ---------------------------------------------------------------------------

function saveTokens(access, refresh) {
    localStorage.setItem("access_token", access);
    localStorage.setItem("refresh_token", refresh);
}

function clearTokens() {
    localStorage.removeItem("access_token");
    localStorage.removeItem("refresh_token");
}

function getAccessToken() {
    return localStorage.getItem("access_token");
}

function getRefreshToken() {
    return localStorage.getItem("refresh_token");
}

// ---------------------------------------------------------------------------
// 3. Authenticated Fetch Wrapper (Auto-refreshes expired access tokens)
// ---------------------------------------------------------------------------

async function authFetch(endpoint, options = {}) {
    const headers = {
        "Content-Type": "application/json",
        ...(options.headers || {}),
    };

    const access = getAccessToken();
    if (access) {
        headers["Authorization"] = `Bearer ${access}`;
    }

    let response = await fetch(`${API_BASE}${endpoint}`, {
        ...options,
        headers,
    });

    // If the access token expired (401), try refreshing it once using the refresh token
    if (response.status === 401 && getRefreshToken()) {
        const refreshed = await tryRefreshToken();
        if (refreshed) {
            headers["Authorization"] = `Bearer ${getAccessToken()}`;
            response = await fetch(`${API_BASE}${endpoint}`, {
                ...options,
                headers,
            });
        }
    }

    return response;
}

async function tryRefreshToken() {
    try {
        const response = await fetch(`${API_BASE}/token/refresh/`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ refresh: getRefreshToken() }),
        });

        if (!response.ok) {
            clearTokens();
            return false;
        }

        const data = await response.json();
        localStorage.setItem("access_token", data.access);
        return true;
    } catch {
        clearTokens();
        return false;
    }
}

// ---------------------------------------------------------------------------
// 4. Profile & Navbar State Management
// ---------------------------------------------------------------------------

async function loadUserProfile() {
    if (!getAccessToken()) {
        renderLoggedOutState();
        return;
    }

    try {
        const response = await authFetch("/profile/");
        if (!response.ok) {
            clearTokens();
            renderLoggedOutState();
            return;
        }

        const user = await response.json();
        renderLoggedInState(user);
    } catch {
        renderLoggedOutState();
    }
}

function renderLoggedInState(user) {
    navGuest.classList.add("hidden");
    navUser.classList.remove("hidden");
    navUserEmail.textContent = user.email;

    const langCode = user.native_language || "";
    const langName = LANGUAGE_LABELS[langCode]
        ? `${LANGUAGE_LABELS[langCode]} (${langCode.toUpperCase()})`
        : "Not set";
    const theta =
        typeof user.vocab_theta === "number" ? user.vocab_theta.toFixed(2) : "0.00";

    const domains = Array.isArray(user.selected_domains) ? user.selected_domains : [];
    const domainPillsHtml = domains.length
        ? `<div class="domain-pills">${domains
              .map(
                  (d) =>
                      `<span class="domain-pill">${DOMAIN_LABELS[d] || d}</span>`
              )
              .join("")}</div>`
        : `<div class="muted small">No specialized domains selected</div>`;

    profileSummary.innerHTML = `
        <div><strong>Signed in:</strong> ${user.email}</div>
        <div><strong>Native Language:</strong> ${langName} &middot; <strong>&theta;:</strong> ${theta}</div>
        ${domainPillsHtml}
    `;
}

function renderLoggedOutState() {
    navGuest.classList.remove("hidden");
    navUser.classList.add("hidden");
    navUserEmail.textContent = "";

    profileSummary.innerHTML = `
        <p class="muted">Not signed in. Log in to personalize vocabulary filtering.</p>
    `;
}

// ---------------------------------------------------------------------------
// 5. Form Handlers: Login, Register, Logout
// ---------------------------------------------------------------------------

loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    hideAlert();

    const email = document.getElementById("login-email").value.trim();
    const password = document.getElementById("login-password").value;

    try {
        const response = await fetch(`${API_BASE}/login/`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email, password }),
        });

        const data = await response.json();

        if (!response.ok) {
            showAlert(data.detail || "Invalid email or password.");
            return;
        }

        saveTokens(data.access, data.refresh);
        loginForm.reset();
        await loadUserProfile();
        showView("view-home");
        showAlert("Logged in successfully.", "success");
    } catch {
        showAlert("Network error while trying to log in.");
    }
});

registerForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    hideAlert();

    const email = document.getElementById("reg-email").value.trim();
    const password = document.getElementById("reg-password").value;
    const nativeLanguage = document.getElementById("reg-language").value;

    const selectedDomains = Array.from(
        registerForm.querySelectorAll('input[name="domain"]:checked')
    ).map((checkbox) => checkbox.value);

    try {
        const response = await fetch(`${API_BASE}/register/`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                email,
                password,
                native_language: nativeLanguage,
                selected_domains: selectedDomains,
            }),
        });

        const data = await response.json();

        if (!response.ok) {
            const firstError = Object.values(data).flat()[0];
            showAlert(firstError || "Registration failed. Please check your inputs.");
            return;
        }

        registerForm.reset();
        showView("view-login");
        showAlert("Account created! Please log in with your new credentials.", "success");
    } catch {
        showAlert("Network error while trying to register.");
    }
});

logoutBtn.addEventListener("click", async () => {
    const refresh = getRefreshToken();

    if (refresh) {
        try {
            await authFetch("/logout/", {
                method: "POST",
                body: JSON.stringify({ refresh }),
            });
        } catch {
            // Even if the server call fails, clear local tokens below
        }
    }

    clearTokens();
    renderLoggedOutState();
    showView("view-home");
    showAlert("You have been logged out.", "success");
});

analyzePlaceholderBtn.addEventListener("click", () => {
    showAlert("NLP vocabulary extraction endpoint will be connected here next!", "success");
});

// Initialize app on page load
loadUserProfile();
