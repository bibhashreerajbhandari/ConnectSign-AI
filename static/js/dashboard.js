
document.addEventListener("DOMContentLoaded", () => {

    // =====================================
    // CONFIGURATION
    // =====================================

    const API = "";

    let pollingInterval = null;
    let lastPendingWord = "";
    let currentSentence = "";
    let activeMode = "word";
    let selectingCandidate = false;


    // =====================================
    // ELEMENTS
    // =====================================

    const videoFeed = document.getElementById("video-feed");
    const camPlaceholder = document.getElementById("cam-placeholder");

    const holdBar = document.getElementById("hold-bar");
    const holdLabel = document.getElementById("hold-label");

    const signLabel = document.getElementById("sign-label");
    const signConf = document.getElementById("sign-conf");

    const pendingActions = document.getElementById("pending-actions");
    const pendingWordDisplay = document.getElementById("pending-word-display");

    const candidatePanel = document.getElementById("candidate-panel");
    const candidateOptions = document.getElementById("candidate-options");

    const sentenceBox = document.getElementById("sentence-box");
    const translatedText = document.getElementById("translated-text");

    const customTextInput = document.getElementById("custom-text-input");

    const toast = document.getElementById("toast");
    const audioPlayer = document.getElementById("audio-player");


    // =====================================
    // LIVE CLOCK
    // =====================================

    function updateClock() {

        const clock = document.getElementById("live-clock");

        if (clock) {
            clock.textContent = new Date().toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit"
            });
        }
    }

    updateClock();
    setInterval(updateClock, 1000);


    // =====================================
    // NAVIGATION
    // =====================================

    const navLinks = document.querySelectorAll(".top-nav a");

    function updateActiveLink() {

        const currentSection = window.location.hash || "#home";

        navLinks.forEach(link => {
            link.classList.toggle(
                "active",
                link.getAttribute("href") === currentSection
            );
        });
    }

    navLinks.forEach(link => {

        link.addEventListener("click", () => {

            navLinks.forEach(item => {
                item.classList.remove("active");
            });

            link.classList.add("active");
        });
    });

    window.addEventListener("hashchange", updateActiveLink);

    updateActiveLink();


    // =====================================
    // TOAST
    // =====================================

    function showToast(message, duration = 2200) {

        if (!toast) return;

        toast.textContent = message;
        toast.classList.add("show");

        setTimeout(() => {
            toast.classList.remove("show");
        }, duration);
    }


    // =====================================
    // API HELPER
    // =====================================

    async function postJSON(endpoint, body = {}) {

        const response = await fetch(`${API}${endpoint}`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(body)

        });

        let data = {};

        try {
            data = await response.json();
        } catch (error) {
            data = {};
        }

        if (!response.ok) {
            throw new Error(data.error || `Request failed: ${endpoint}`);
        }

        return data;
    }


    // =====================================
    // MODE SWITCHING
    // =====================================

    const wordModeButton = document.getElementById("word-mode");
    const letterModeButton = document.getElementById("asl-mode");

    function updateModeAppearance(mode) {

        activeMode = mode;

        const isWordMode = mode === "word";

        wordModeButton?.classList.toggle("active", isWordMode);
        letterModeButton?.classList.toggle("active", !isWordMode);

        wordModeButton?.setAttribute(
            "aria-pressed",
            String(isWordMode)
        );

        letterModeButton?.setAttribute(
            "aria-pressed",
            String(!isWordMode)
        );

        const modeLabel = document.getElementById("selected-mode-label");

        if (modeLabel) {
            modeLabel.textContent = isWordMode
                ? "WORD MODE · WORD RECOGNITION"
                : "LETTER MODE · ASL ALPHABET RECOGNITION";
        }
    }


    async function setRecognitionMode(mode) {

        if (mode !== "word" && mode !== "letter") return;

        try {

            const data = await postJSON("/api/set_mode", {
                mode: mode
            });

            updateModeAppearance(mode);

            pendingActions?.classList.remove("show");
            candidatePanel?.classList.remove("show");

            if (candidateOptions) {
                candidateOptions.innerHTML = "";
            }

            lastPendingWord = "";

            showToast(
                mode === "word"
                    ? "Word Mode selected"
                    : "Letter Mode selected"
            );

            if (pollingInterval) {
                await pollState();
            }

        } catch (error) {

            console.error("Mode switching error:", error);

            showToast(error.message || "Could not switch mode");

        }
    }


    wordModeButton?.addEventListener("click", () => {
        setRecognitionMode("word");
    });

    letterModeButton?.addEventListener("click", () => {
        setRecognitionMode("letter");
    });


    // Load the mode currently selected by the backend.

    async function loadInitialMode() {

        try {

            const response = await fetch(`${API}/api/state`);

            const data = await response.json();

            updateModeAppearance(data.mode || "word");

        } catch (error) {

            updateModeAppearance("word");

        }
    }

    loadInitialMode();


    // =====================================
    // START CAMERA
    // =====================================

    document.getElementById("btn-start-cam")?.addEventListener(
        "click",
        () => {

            videoFeed.src = `${API}/video_feed?t=${Date.now()}`;

            videoFeed.style.display = "block";

            camPlaceholder.style.display = "none";

            document.getElementById("btn-start-cam").style.display =
                "none";

            document.getElementById("btn-stop-cam").style.display =
                "inline-flex";

            startPolling();

        }
    );


    // =====================================
    // STOP CAMERA
    // =====================================

    document.getElementById("btn-stop-cam")?.addEventListener(
        "click",
        async () => {

            try {

                await fetch(`${API}/api/stop_camera`, {
                    method: "POST"
                });

            } catch (error) {

                console.error("Camera stop error:", error);

            }

            videoFeed.src = "";

            videoFeed.style.display = "none";

            camPlaceholder.style.display = "flex";

            document.getElementById("btn-start-cam").style.display =
                "inline-flex";

            document.getElementById("btn-stop-cam").style.display =
                "none";

            pendingActions?.classList.remove("show");

            candidatePanel?.classList.remove("show");

            if (candidateOptions) {
                candidateOptions.innerHTML = "";
            }

            lastPendingWord = "";

            stopPolling();

        }
    );


    // =====================================
    // POLLING
    // =====================================

    function startPolling() {

        stopPolling();

        pollState();

        pollingInterval = setInterval(pollState, 400);
    }


    function stopPolling() {

        if (pollingInterval) {

            clearInterval(pollingInterval);

            pollingInterval = null;

        }
    }


    async function pollState() {

        try {

            const response = await fetch(`${API}/api/state`);

            if (!response.ok) {
                throw new Error("Could not get recognition state");
            }

            const data = await response.json();

            updateUI(data);

        } catch (error) {

            console.error("Recognition state error:", error);

        }
    }


    // =====================================
    // UPDATE RECOGNITION INTERFACE
    // =====================================

    function updateUI(data) {

        if (data.mode) {
            updateModeAppearance(data.mode);
        }

        if (holdBar) {
            holdBar.style.width = (data.hold_progress || 0) + "%";
        }


        if (data.current_sign) {

            if (holdLabel) {
                holdLabel.textContent =
                    `Detecting: ${data.current_sign} — keep holding`;
            }

            if (signLabel) {
                signLabel.textContent = data.current_sign;
            }

            if (signConf) {
                signConf.textContent =
                    `${data.confidence ?? 0}% confidence`;
            }

        } else {

            if (holdLabel) {
                holdLabel.textContent = data.capture_locked
                    ? "Remove your hand for the next sign"
                    : "Hold a sign steady to capture it";
            }

            if (signLabel) {
                signLabel.textContent = "—";
            }

            if (signConf) {
                signConf.textContent = "";
            }
        }


        // WORD MODE: pending confirmation

        if (data.pending_word) {

            if (data.pending_word !== lastPendingWord) {

                lastPendingWord = data.pending_word;

                if (pendingWordDisplay) {
                    pendingWordDisplay.textContent =
                        data.pending_word.toUpperCase();
                }
            }

            pendingActions?.classList.add("show");

        } else {

            lastPendingWord = "";

            pendingActions?.classList.remove("show");
        }


        // LETTER MODE: candidate suggestions

        if (
            data.mode === "letter" &&
            !data.pending_word &&
            !data.capture_locked &&
            !selectingCandidate
        ) {

            renderCandidates(data.candidates || []);

        } else {

            candidatePanel?.classList.remove("show");
        }


        // SENTENCE

        currentSentence = data.sentence || "";

        renderSentence(data.sentence_words || []);

    }


    // =====================================
    // TOP THREE CANDIDATES
    // =====================================

    function renderCandidates(candidates) {

        if (!candidatePanel || !candidateOptions) return;

        if (!Array.isArray(candidates) || candidates.length === 0) {

            candidatePanel.classList.remove("show");

            candidateOptions.innerHTML = "";

            return;
        }

        candidatePanel.classList.add("show");

        candidateOptions.innerHTML = "";

        candidates.slice(0, 3).forEach((item, index) => {

            const letter =
                typeof item === "string"
                    ? item
                    : item.letter;

            if (!letter) return;

            const button = document.createElement("button");

            button.type = "button";

            button.className = "candidate-option";

            const letterElement = document.createElement("strong");

            letterElement.textContent = letter;

            const description = document.createElement("span");

            description.textContent =
                index === 0 ? "Best match" : "Alternative";

            button.appendChild(letterElement);

            button.appendChild(description);

            button.addEventListener("click", () => {
                selectCandidate(letter);
            });

            candidateOptions.appendChild(button);

        });

    }


    // =====================================
    // SELECT LETTER
    // =====================================

    async function selectCandidate(letter) {

        if (selectingCandidate) return;

        selectingCandidate = true;

        try {

            await postJSON("/api/select_candidate", {
                letter: letter
            });

            candidatePanel?.classList.remove("show");

            showToast(`Selected ${letter}`);

            await pollState();

        } catch (error) {

            console.error("Candidate selection error:", error);

            showToast(
                error.message ||
                "Letter selection is not connected to the backend yet"
            );

        } finally {

            selectingCandidate = false;

        }
    }


    // =====================================
    // SENTENCE DISPLAY
    // =====================================

    function renderSentence(words) {

        if (!sentenceBox) return;

        if (!Array.isArray(words) || words.length === 0) {

            sentenceBox.innerHTML = "";

            sentenceBox.classList.add("empty");

            return;
        }

        sentenceBox.classList.remove("empty");

        sentenceBox.innerHTML = "";

        words.forEach(word => {

            const chip = document.createElement("span");

            chip.className = "word-chip";

            chip.textContent = word;

            sentenceBox.appendChild(chip);

        });

    }


    // =====================================
    // CONFIRM AND ADD
    // =====================================

    document.getElementById("btn-confirm")?.addEventListener(
        "click",
        async () => {

            try {

                await postJSON("/api/confirm_word");

                pendingActions?.classList.remove("show");

                lastPendingWord = "";

                showToast("Added to sentence!");

                await pollState();

            } catch (error) {

                console.error("Confirm error:", error);

                showToast(error.message || "Could not add sign");

            }

        }
    );


    // =====================================
    // SKIP WORD
    // =====================================

    document.getElementById("btn-skip")?.addEventListener(
        "click",
        async () => {

            try {

                await postJSON("/api/skip_word");

                pendingActions?.classList.remove("show");

                lastPendingWord = "";

                await pollState();

            } catch (error) {

                console.error("Skip error:", error);

                showToast("Could not skip sign");

            }

        }
    );


    // =====================================
    // ADD CUSTOM TEXT
    // =====================================

    document.getElementById("btn-add-custom")?.addEventListener(
        "click",
        addCustomText
    );

    customTextInput?.addEventListener("keydown", event => {

        if (event.key === "Enter") {
            addCustomText();
        }

    });


    async function addCustomText() {

        const text = customTextInput?.value.trim();

        if (!text) return;

        try {

            await postJSON("/api/add_custom_text", {
                text: text
            });

            customTextInput.value = "";

            showToast(`Added "${text}"`);

            await pollState();

        } catch (error) {

            console.error("Add custom text error:", error);

            showToast(error.message || "Could not add text");

        }
    }


    // =====================================
    // UNDO
    // =====================================

    document.getElementById("btn-undo")?.addEventListener(
        "click",
        async () => {

            try {

                await postJSON("/api/remove_last_word");

                showToast("Last item removed");

                await pollState();

            } catch (error) {

                console.error("Undo error:", error);

                showToast(error.message || "Undo failed");

            }

        }
    );


    // =====================================
    // CLEAR SENTENCE
    // =====================================

    document.getElementById("btn-clear")?.addEventListener(
        "click",
        async () => {

            try {

                await postJSON("/api/clear_sentence");

                if (translatedText) {

                    translatedText.textContent =
                        "Translation appears here";

                    translatedText.className =
                        "translated-text empty";
                }

                showToast("Sentence cleared");

                await pollState();

            } catch (error) {

                console.error("Clear error:", error);

                showToast(error.message || "Could not clear sentence");

            }

        }
    );


    // =====================================
    // TRANSLATION
    // =====================================

    document.getElementById("btn-translate")?.addEventListener(
        "click",
        async () => {

            if (!currentSentence.trim()) {

                showToast("No sentence yet");

                return;
            }

            try {

                const language =
                    document.getElementById("lang-select").value;

                const data = await postJSON("/api/translate", {

                    sentence: currentSentence,

                    language: language

                });

                if (translatedText) {

                    translatedText.className = "translated-text";

                    translatedText.textContent =
                        data.translated || data.error || "—";
                }

            } catch (error) {

                console.error("Translation error:", error);

                showToast(error.message || "Translation failed");

            }

        }
    );


    // =====================================
    // SPEECH BUTTONS
    // =====================================

    document.getElementById("btn-speak")?.addEventListener(
        "click",
        () => {

            const language =
                document.getElementById("lang-select").value;

            speakSentence(currentSentence, language);

        }
    );


    document.getElementById("btn-speak-en")?.addEventListener(
        "click",
        () => {

            speakSentence(currentSentence, "English");

        }
    );


    // =====================================
    // SPEAK SENTENCE
    // =====================================

    async function speakSentence(sentence, language) {

        if (!sentence.trim()) {

            showToast("Nothing to speak");

            return;
        }

        try {

            const response = await fetch(`${API}/api/speak`, {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    sentence: sentence,
                    language: language
                })

            });

            if (!response.ok) {

                showToast("Speech unavailable");

                return;
            }

            const blob = await response.blob();

            const url = URL.createObjectURL(blob);

            audioPlayer.src = url;

            await audioPlayer.play();

            audioPlayer.onended = () => {
                URL.revokeObjectURL(url);
            };

        } catch (error) {

            console.error("Speech error:", error);

            showToast("Speech network error");

        }

    }

});
