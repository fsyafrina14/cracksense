"use strict";

document.addEventListener("DOMContentLoaded", () => {
    const $ = id => document.getElementById(id);

    const fmtNumber = value => Number(value ?? 0).toLocaleString("id-ID");
    const fmtPercent = value => Number(value ?? 0).toFixed(2) + "%";

    function setText(id, value) {
        const el = $(id);
        if (el) el.textContent = value;
    }

    function setImage(id, src) {
        const el = $(id);
        if (el && src) el.src = src;
    }

    function setStatus(id, message, type = "") {
        const box = $(id);
        if (!box) return;
        box.className = "status-box" + (type ? " " + type : "");
        box.textContent = message;
        box.hidden = false;
    }

    function clearStatus(id) {
        const box = $(id);
        if (box) box.hidden = true;
    }

    function renderBoxesTable(tbodyId, boxes, emptyMsg) {
        const tbody = $(tbodyId);
        if (!tbody) return;
        tbody.replaceChildren();

        if (!boxes || !boxes.length) {
            const tr = document.createElement("tr");
            const td = document.createElement("td");
            td.colSpan = 5;
            td.className = "empty-cell";
            td.textContent = emptyMsg;
            tr.appendChild(td);
            tbody.appendChild(tr);
            return;
        }

        boxes.forEach(box => {
            const tr = document.createElement("tr");
            const cells = [
                "#" + box.id,
                `${box.x}, ${box.y}`,
                `${box.w} × ${box.h} px`,
                fmtNumber(box.area_px) + " px",
            ];
            cells.forEach(val => {
                const td = document.createElement("td");
                td.textContent = val;
                tr.appendChild(td);
            });

            const sevTd = document.createElement("td");
            const badge = document.createElement("span");
            badge.className = "pill-sev " + (box.severity || "Ringan");
            badge.textContent = box.severity || "Ringan";
            sevTd.appendChild(badge);
            tr.appendChild(sevTd);

            tbody.appendChild(tr);
        });
    }

    function renderSeverityCard(panelId, labelId, pctId, barId, descId, stats) {
        const panel = $(panelId);
        if (panel) {
            panel.className =
                "card severity-card severity-" + (stats.warna_tingkat || "neutral");
        }
        setText(labelId, stats.tingkat_keretakan || "Tidak Terdeteksi");
        setText(pctId, fmtPercent(stats.percentage));
        if (descId) {
            setText(descId, stats.keterangan_keretakan || "");
        }
        const bar = $(barId);
        if (bar) {
            // Skala visual 0-8% penuh
            const width = Math.max(0, Math.min(100, Number(stats.percentage || 0) * 12.5));
            bar.style.width = width + "%";
        }
    }

    // ======================================
    // 1. NAVIGASI & SIDEBAR RESPONSIF
    // ======================================

    const pages = {
        beranda: "Beranda",
        deteksi: "Deteksi Retakan",
        video: "Analisis Video",
        kamera: "Real-time Kamera",
        evaluasi: "Evaluasi Dataset",
        tentang: "Tentang Sistem",
    };

    const sidebar = $("sidebar");
    const backdrop = $("sidebarBackdrop");
    const menuToggle = $("menuToggle");

    function closeSidebar() {
        sidebar?.classList.remove("open");
        if (backdrop) backdrop.hidden = true;
        menuToggle?.setAttribute("aria-expanded", "false");
    }

    function openSidebar() {
        sidebar?.classList.add("open");
        if (backdrop) backdrop.hidden = false;
        menuToggle?.setAttribute("aria-expanded", "true");
    }

    menuToggle?.addEventListener("click", () => {
        if (sidebar?.classList.contains("open")) closeSidebar();
        else openSidebar();
    });

    $("sidebarClose")?.addEventListener("click", closeSidebar);
    backdrop?.addEventListener("click", closeSidebar);

    let evaluationLoaded = false;
    let evaluationLoading = false;
    let samplesLoaded = false;

    function navigate() {
        const requested = location.hash.slice(1);
        const page = Object.prototype.hasOwnProperty.call(pages, requested)
            ? requested
            : "beranda";

        // Matikan kamera bila pengguna berpindah dari halaman kamera
        if (page !== "kamera" && cameraActive) {
            stopCamera();
        }

        document.querySelectorAll(".page").forEach(el => {
            el.classList.toggle("active", el.id === page);
        });

        document.querySelectorAll(".sidebar-nav .nav-item").forEach(el => {
            el.classList.toggle("active", el.dataset.page === page);
        });

        setText("topbarTitle", pages[page]);
        closeSidebar();

        if (page === "evaluasi" && !evaluationLoaded && !evaluationLoading) {
            loadEvaluation();
        }
        if (page === "deteksi" && !samplesLoaded) {
            loadSamples();
        }
        if (page === "kamera") {
            refreshCameraList();
        }

        window.scrollTo(0, 0);
    }

    window.addEventListener("hashchange", navigate);

    // ======================================
    // 2. LIGHTBOX TAHAPAN PENGOLAHAN CITRA
    // ======================================

    const lightbox = $("stageLightbox");

    function openLightbox(title, src) {
        if (!lightbox || !src) return;
        setText("lightboxTitle", title);
        setImage("lightboxImage", src);
        lightbox.hidden = false;
    }

    function closeLightbox() {
        if (lightbox) lightbox.hidden = true;
    }

    $("closeLightbox")?.addEventListener("click", closeLightbox);
    lightbox?.addEventListener("click", event => {
        if (event.target === lightbox) closeLightbox();
    });
    document.addEventListener("keydown", event => {
        if (event.key === "Escape") closeLightbox();
    });

    document.querySelectorAll(".stage-thumb").forEach(btn => {
        btn.addEventListener("click", () => {
            const img = btn.querySelector("img");
            const label = btn.dataset.stageLabel || "Tahapan Citra";
            if (img && img.src) openLightbox(label, img.src);
        });
    });

    // ======================================
    // 3. MODUL DETEKSI FOTO STATIS
    // ======================================

    let selectedFile = null;
    let groundTruthFile = null;
    let previewUrl = null;
    let imageProcessing = false;
    let imageInputVersion = 0;
    let imageMode = "automatic";

    $("toggleConfigBtn")?.addEventListener("click", () => {
        const panel = $("imageConfigPanel");
        if (!panel) return;
        panel.hidden = !panel.hidden;
        setText(
            "toggleConfigBtn",
            panel.hidden ? "Tampilkan Panel Input" : "Sembunyikan Panel Input"
        );
    });

    function updateImageButton() {
        const btn = $("detectBtn");
        if (!btn) return;
        const ready =
            Boolean(selectedFile) &&
            (imageMode === "automatic" || Boolean(groundTruthFile));
        btn.disabled = imageProcessing || !ready;
        if (!imageProcessing) {
            btn.textContent =
                imageMode === "automatic"
                    ? "Mulai Analisis Retakan"
                    : "Mulai Deteksi + Evaluasi";
        }
    }

    function imageInputChanged() {
        imageInputVersion++;
        clearStatus("detectStatus");
        updateImageButton();
    }

    function setImageMode(newMode) {
        imageMode = newMode;
        document.querySelectorAll('input[name="detectionMode"]').forEach(el => {
            el.checked = el.value === newMode;
        });
        $("automaticCard")?.classList.toggle("active", newMode === "automatic");
        $("evaluationCard")?.classList.toggle("active", newMode === "evaluation");
        if ($("groundTruthSection")) {
            $("groundTruthSection").hidden = newMode !== "evaluation";
        }
        imageInputChanged();
    }

    document.querySelectorAll('input[name="detectionMode"]').forEach(input => {
        input.addEventListener("change", e => setImageMode(e.target.value));
    });

    $("imageUseRoi")?.addEventListener("change", e => {
        if ($("imageRoiTopRow")) {
            $("imageRoiTopRow").hidden = !e.target.checked;
        }
        imageInputChanged();
    });

    $("imageRoiTop")?.addEventListener("input", e => {
        setText("imageRoiTopValue", e.target.value + "%");
        imageInputChanged();
    });

    $("percentile")?.addEventListener("input", e => {
        setText("percentileValue", e.target.value);
        imageInputChanged();
    });

    $("minArea")?.addEventListener("input", e => {
        setText("minAreaValue", e.target.value);
        imageInputChanged();
    });

    $("detectMethod")?.addEventListener("change", () => {
        const m = $("detectMethod")?.value;
        setText(
            "detectSubtitle",
            m === "fast_classical"
                ? "Analisis kerusakan permukaan jalan menggunakan Fast Classical (CLAHE + Multi-scale Black-Hat)"
                : "Analisis kerusakan permukaan jalan menggunakan metode Meijering V8"
        );
        imageInputChanged();
    });

    // Before / After toggle pada stage hasil
    $("viewAfterBtn")?.addEventListener("click", () => {
        $("viewAfterBtn")?.classList.add("active");
        $("viewBeforeBtn")?.classList.remove("active");
        if ($("detectedResult")) $("detectedResult").hidden = false;
        if ($("originalResult")) $("originalResult").hidden = true;
    });

    $("viewBeforeBtn")?.addEventListener("click", () => {
        $("viewBeforeBtn")?.classList.add("active");
        $("viewAfterBtn")?.classList.remove("active");
        if ($("detectedResult")) $("detectedResult").hidden = true;
        if ($("originalResult")) $("originalResult").hidden = false;
    });

    function setRoadImageFile(file) {
        if (!file) return;
        const extOK = /\.(jpg|jpeg|png|webp)$/i.test(file.name);
        if (!extOK) {
            setStatus("detectStatus", "Foto jalan harus JPG, JPEG, PNG, atau WEBP.", "error");
            return;
        }
        if (file.size > 10 * 1024 * 1024) {
            setStatus("detectStatus", "Ukuran foto maksimal 10 MB.", "error");
            return;
        }

        if (previewUrl) URL.revokeObjectURL(previewUrl);
        selectedFile = file;
        previewUrl = URL.createObjectURL(file);

        setImage("previewImage", previewUrl);
        setText("fileName", file.name);
        setText("fileSize", (file.size / 1024 / 1024).toFixed(2) + " MB");
        if ($("previewBox")) $("previewBox").hidden = false;

        imageInputChanged();
    }

    const imageInput = $("imageInput");
    const dropZone = $("dropZone");

    imageInput?.addEventListener("change", () => setRoadImageFile(imageInput.files[0]));

    dropZone?.addEventListener("dragover", e => {
        e.preventDefault();
        dropZone.classList.add("dragging");
    });
    dropZone?.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
    dropZone?.addEventListener("drop", e => {
        e.preventDefault();
        dropZone.classList.remove("dragging");
        const f = e.dataTransfer?.files[0];
        if (f) setRoadImageFile(f);
    });

    $("removeImage")?.addEventListener("click", () => {
        selectedFile = null;
        if (imageInput) imageInput.value = "";
        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }
        $("previewImage")?.removeAttribute("src");
        if ($("previewBox")) $("previewBox").hidden = true;
        if ($("results")) $("results").hidden = true;
        imageInputChanged();
    });

    // Ground Truth input
    const gtInput = $("groundTruthInput");
    gtInput?.addEventListener("change", () => {
        const file = gtInput.files[0];
        if (!file) return;
        if (!/\.(png|jpg|jpeg|mat)$/i.test(file.name)) {
            setStatus("detectStatus", "Ground truth harus PNG, JPG, JPEG, atau MAT.", "error");
            gtInput.value = "";
            return;
        }
        groundTruthFile = file;
        setText("gtFileName", file.name);
        if ($("gtFileInfo")) $("gtFileInfo").hidden = false;
        imageInputChanged();
    });

    $("removeGT")?.addEventListener("click", () => {
        groundTruthFile = null;
        if (gtInput) gtInput.value = "";
        if ($("gtFileInfo")) $("gtFileInfo").hidden = true;
        imageInputChanged();
    });

    // Muat contoh sampel cepat untuk demo presentasi
    async function loadSamples() {
        samplesLoaded = true;
        try {
            const res = await fetch("/api/samples");
            const data = await res.json();
            if (!res.ok || !data.success || !data.samples?.length) return;

            const strip = $("samplesStrip");
            const list = $("samplesList");
            if (!strip || !list) return;

            list.replaceChildren();
            data.samples.forEach(sample => {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "sample-btn";
                btn.textContent = sample.label;
                btn.addEventListener("click", async () => {
                    try {
                        setStatus("detectStatus", "Memuat sampel " + sample.name + "...");
                        const r = await fetch(sample.url);
                        const blob = await r.blob();
                        const file = new File([blob], sample.name, {
                            type: blob.type || "image/jpeg",
                        });
                        setRoadImageFile(file);

                        // Atur ROI otomatis sesuai jenis sampel (jalan perspektif vs top-down)
                        if ($("imageUseRoi")) {
                            $("imageUseRoi").checked = Boolean(sample.use_roi);
                            if ($("imageRoiTopRow")) {
                                $("imageRoiTopRow").hidden = !sample.use_roi;
                            }
                        }
                        clearStatus("detectStatus");
                    } catch (err) {
                        setStatus("detectStatus", "Gagal memuat sampel: " + err.message, "error");
                    }
                });
                list.appendChild(btn);
            });
            strip.hidden = false;
        } catch {
            // Abaikan bila sampel tidak tersedia
        }
    }

    // Submit deteksi foto
    $("detectBtn")?.addEventListener("click", async () => {
        if (imageProcessing || !selectedFile) return;
        if (imageMode === "evaluation" && !groundTruthFile) {
            setStatus("detectStatus", "Upload file ground truth terlebih dahulu.", "error");
            return;
        }

        const ver = imageInputVersion;
        const form = new FormData();
        form.append("image", selectedFile);
        form.append("mode", imageMode);
        form.append("method", $("detectMethod")?.value || "meijering");
        form.append("percentile", $("percentile")?.value || "98");
        form.append("min_area", $("minArea")?.value || "20");
        form.append("use_roi", $("imageUseRoi")?.checked ? "true" : "false");
        form.append(
            "roi_top",
            String((Number($("imageRoiTop")?.value || 42) / 100).toFixed(2))
        );
        form.append("draw_boxes", $("imageDrawBoxes")?.checked ? "true" : "false");

        if (imageMode === "evaluation") {
            form.append("ground_truth", groundTruthFile);
            form.append(
                "invert_gt",
                $("invertGroundTruth")?.checked ? "true" : "false"
            );
        }

        imageProcessing = true;
        updateImageButton();
        setText("detectBtn", "Sedang Memproses...");
        setStatus("detectStatus", "Menjalankan pipeline pengolahan citra...");

        try {
            const res = await fetch("/api/detect", { method: "POST", body: form });
            const data = await res.json();
            if (!res.ok || !data.success) {
                throw new Error(data.error || "Analisis gambar gagal.");
            }
            if (ver !== imageInputVersion) return;

            // Tampilan utama
            setImage("detectedResult", data.images.result);
            setImage("originalResult", data.images.original);
            $("viewAfterBtn")?.click();

            // 7-step filmstrip
            setImage("thumbOriginal", data.images.original);
            setImage("grayResult", data.images.grayscale);
            setImage("meijeringResult", data.images.meijering);
            setImage("thresholdResult", data.images.threshold);
            setImage("maskResult", data.images.mask);
            setImage("skeletonResult", data.images.skeleton);
            setImage("thumbResult", data.images.result);

            const isFast = ($("detectMethod")?.value || "meijering") === "fast_classical";
            setText("stageFilterLabel", isFast ? "Black-Hat" : "Meijering V8");
            setText("resultMethodPill", data.stats.method_label || "Meijering V8");

            // Ringkasan KPI
            setText("statBoxes", fmtNumber(data.stats.jumlah_retakan));
            setText("statPixels", fmtNumber(data.stats.pixels) + " px");
            setText("statPercent", fmtPercent(data.stats.percentage));
            setText("statTime", Number(data.stats.processing_time_s || 0).toFixed(2) + " s");

            // Detail morfologi
            setText("jumlahSegmen", fmtNumber(data.stats.jumlah_segmen));
            setText("panjangTotal", fmtNumber(data.stats.panjang_total_px) + " px");
            setText("segmenTerpanjang", fmtNumber(data.stats.panjang_terpanjang_px) + " px");
            setText("statTotal", fmtNumber(data.stats.total) + " px");

            renderSeverityCard(
                "severityPanel",
                "severityLabel",
                "severityPercent",
                "severityProgress",
                "severityDescription",
                data.stats
            );

            setText(
                "interpretasiRetakan",
                `Terdeteksi ${fmtNumber(data.stats.jumlah_retakan)} klaster retakan (${fmtNumber(data.stats.pixels)} piksel atau ${fmtPercent(data.stats.percentage)} dari area analisis) dengan total kerangka skeleton ${fmtNumber(data.stats.panjang_total_px)} px. Kategori kondisi: ${data.stats.tingkat_keretakan}.`
            );

            renderBoxesTable(
                "imageBoxesBody",
                data.stats.boxes,
                "Tidak ada klaster retakan yang melewati batas minimum."
            );

            if ($("downloadResult")) {
                $("downloadResult").href = data.images.result;
            }

            // Evaluasi langsung bila ada ground truth
            const evalCard = $("liveEvaluationResults");
            if (evalCard) {
                if (data.evaluation) {
                    const ev = data.evaluation;
                    setImage("gtResult", data.images.ground_truth);
                    setImage("evaluationOverlay", data.images.evaluation_overlay);
                    setImage("classificationMask", data.images.classification_mask);
                    setText("livePrecision", fmtPercent(ev.precision));
                    setText("liveRecall", fmtPercent(ev.recall));
                    setText("liveF1", fmtPercent(ev.f1_score));
                    setText("liveIoU", fmtPercent(ev.iou));
                    setText("liveMSE", Number(ev.mse ?? 0).toFixed(5));
                    setText("liveTP", fmtNumber(ev.tp));
                    setText("liveFP", fmtNumber(ev.fp));
                    setText("liveFN", fmtNumber(ev.fn));
                    setText(
                        "liveEvaluationInterpretation",
                        `Algoritma menghasilkan ${fmtNumber(ev.tp)} piksel True Positive, ${fmtNumber(ev.fp)} False Positive, dan ${fmtNumber(ev.fn)} False Negative dengan F1-Score ${fmtPercent(ev.f1_score)}, IoU ${fmtPercent(ev.iou)}, serta MSE ${Number(ev.mse ?? 0).toFixed(5)}.`
                    );
                    if ($("downloadEvaluation")) {
                        $("downloadEvaluation").href = data.images.evaluation_overlay;
                    }
                    evalCard.hidden = false;
                } else {
                    evalCard.hidden = true;
                }
            }

            if ($("results")) {
                $("results").hidden = false;
                $("results").scrollIntoView({ behavior: "smooth", block: "start" });
            }

            setStatus(
                "detectStatus",
                `Analisis selesai dalam ${Number(data.stats.processing_time_s || 0).toFixed(2)} detik.`,
                "success"
            );
        } catch (err) {
            setStatus("detectStatus", err.message || "Terjadi kesalahan saat analisis.", "error");
        } finally {
            imageProcessing = false;
            updateImageButton();
        }
    });

    // ======================================
    // 4. MODUL ANALISIS VIDEO
    // ======================================

    let selectedVideoFile = null;
    let videoProcessing = false;
    let videoPollTimer = null;

    function updateVideoBtn() {
        const btn = $("analyzeVideoBtn");
        if (!btn) return;
        btn.disabled = videoProcessing || !selectedVideoFile;
        if (!videoProcessing) btn.textContent = "Mulai Analisis Video";
    }

    function setVideoFile(file) {
        if (!file) return;
        if (!/\.(mp4|webm|avi|mov|mkv)$/i.test(file.name)) {
            setStatus("videoStatus", "Format video harus MP4, WEBM, AVI, MOV, atau MKV.", "error");
            return;
        }
        if (file.size > 100 * 1024 * 1024) {
            setStatus("videoStatus", "Ukuran file video maksimal 100 MB.", "error");
            return;
        }
        selectedVideoFile = file;
        setText("videoFileName", file.name);
        setText("videoFileSize", (file.size / 1024 / 1024).toFixed(2) + " MB");
        if ($("videoFileChip")) $("videoFileChip").hidden = false;
        clearStatus("videoStatus");
        updateVideoBtn();
    }

    const videoInput = $("videoInput");
    const videoDropZone = $("videoDropZone");

    videoInput?.addEventListener("change", () => setVideoFile(videoInput.files[0]));
    videoDropZone?.addEventListener("dragover", e => {
        e.preventDefault();
        videoDropZone.classList.add("dragging");
    });
    videoDropZone?.addEventListener("dragleave", () => videoDropZone.classList.remove("dragging"));
    videoDropZone?.addEventListener("drop", e => {
        e.preventDefault();
        videoDropZone.classList.remove("dragging");
        const f = e.dataTransfer?.files[0];
        if (f) setVideoFile(f);
    });

    $("removeVideoBtn")?.addEventListener("click", () => {
        selectedVideoFile = null;
        if (videoInput) videoInput.value = "";
        if ($("videoFileChip")) $("videoFileChip").hidden = true;
        if ($("videoResults")) $("videoResults").hidden = true;
        if ($("videoProgressPanel")) $("videoProgressPanel").hidden = true;
        clearStatus("videoStatus");
        updateVideoBtn();
    });

    $("videoPercentile")?.addEventListener("input", e => setText("videoPercentileValue", e.target.value));
    $("videoMinArea")?.addEventListener("input", e => setText("videoMinAreaValue", e.target.value));
    $("videoSensitivity")?.addEventListener("input", e => setText("videoSensitivityValue", e.target.value));
    $("videoRoiTop")?.addEventListener("input", e => setText("videoRoiTopValue", e.target.value + "%"));

    function renderVideoTimeline(points) {
        const container = $("videoTimelineChart");
        if (!container) return;
        container.replaceChildren();

        if (!points || !points.length) {
            container.textContent = "Belum ada data timeline.";
            return;
        }

        const ns = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(ns, "svg");
        svg.setAttribute("viewBox", "0 0 600 220");
        svg.setAttribute("role", "img");
        svg.setAttribute("aria-label", "Grafik persentase kerusakan jalan terhadap waktu video");

        const left = 46;
        const right = 580;
        const top = 16;
        const bottom = 186;
        const maxVal = Math.max(5, ...points.map(p => Number(p.percentage || 0)));

        const add = (tag, attrs) => {
            const el = document.createElementNS(ns, tag);
            Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
            svg.appendChild(el);
            return el;
        };

        for (let step = 0; step <= 4; step++) {
            const val = (maxVal / 4) * step;
            const y = bottom - (val / maxVal) * (bottom - top);
            add("line", { x1: left, y1: y, x2: right, y2: y, stroke: "#ebe2e4" });
            const lbl = add("text", {
                x: left - 8,
                y: y + 4,
                "font-size": 11,
                "text-anchor": "end",
                fill: "#5a484c",
            });
            lbl.textContent = val.toFixed(1) + "%";
        }

        const coords = points.map((p, idx) => {
            const x =
                points.length === 1
                    ? (left + right) / 2
                    : left + (idx / (points.length - 1)) * (right - left);
            const y =
                bottom -
                (Math.min(maxVal, Math.max(0, Number(p.percentage || 0))) / maxVal) *
                    (bottom - top);
            return [x, y];
        });

        const areaPath =
            `M ${coords[0][0]},${bottom} ` +
            coords.map(c => `L ${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ") +
            ` L ${coords[coords.length - 1][0]},${bottom} Z`;

        add("path", { d: areaPath, fill: "rgba(122, 22, 45, 0.12)" });
        add("polyline", {
            points: coords.map(c => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" "),
            fill: "none",
            stroke: "#7a162d",
            "stroke-width": 2.5,
            "stroke-linejoin": "round",
        });

        const firstT = points[0].t ?? 0;
        const lastT = points[points.length - 1].t ?? 0;
        const tStartLbl = add("text", { x: left, y: 208, "font-size": 11, fill: "#5a484c" });
        tStartLbl.textContent = `${firstT}s`;
        const tEndLbl = add("text", {
            x: right,
            y: 208,
            "font-size": 11,
            "text-anchor": "end",
            fill: "#5a484c",
        });
        tEndLbl.textContent = `${lastT}s`;

        container.appendChild(svg);
    }

    async function pollVideoJob(jobId) {
        try {
            const res = await fetch("/api/video/status/" + encodeURIComponent(jobId));
            const data = await res.json();
            if (!res.ok || !data.success) {
                throw new Error(data.error || "Gagal memeriksa status video.");
            }

            const pct = Number(data.progress || 0);
            setText("videoProgressPct", pct + "%");
            setText("videoProgressStage", data.stage || "Memproses video...");
            setText(
                "videoProgressDetail",
                `Frame dianalisis: ${fmtNumber(data.analyzed_frames || 0)}`
            );
            if ($("videoProgressBar")) {
                $("videoProgressBar").style.width = pct + "%";
            }

            if (data.status === "processing") {
                videoPollTimer = setTimeout(() => pollVideoJob(jobId), 450);
                return;
            }

            if (data.status === "error") {
                throw new Error(data.error || "Pemrosesan video gagal.");
            }

            // Selesai! Render hasil video
            const s = data.summary;
            const player = $("annotatedVideoPlayer");
            if (player) {
                player.src = data.video_url + "?t=" + Date.now();
                player.load();
            }
            if ($("videoDownloadBtn")) {
                $("videoDownloadBtn").href = data.download_url;
            }
            setText("videoResMeta", `${s.width}×${s.height} · ${s.out_fps} FPS`);
            setText("vidDuration", `${s.duration_s} s (${fmtNumber(s.analyzed_frames)} frame)`);
            setText("vidAvgBoxes", String(s.avg_boxes));
            setText("vidMaxBoxes", fmtNumber(s.max_boxes));
            setText("vidAvgPct", fmtPercent(s.avg_percentage));
            setText("vidMaxPct", fmtPercent(s.max_percentage));
            setText("vidProcTime", s.processing_time_s + " s");

            renderSeverityCard(
                "videoSeverityPanel",
                "videoSeverityLabel",
                "videoSeverityPercent",
                "videoSeverityProgress",
                "videoSeverityDesc",
                {
                    tingkat_keretakan: s.tingkat_keretakan,
                    warna_tingkat: s.warna_tingkat,
                    keterangan_keretakan: s.keterangan_keretakan,
                    percentage: s.avg_percentage,
                }
            );

            renderVideoTimeline(data.timeline);

            if (data.peak_frame_image) {
                setImage("peakFrameImage", data.peak_frame_image);
                setText(
                    "peakFrameMeta",
                    `Terjadi pada detik ke-${s.peak_timestamp_s}s · ${fmtNumber(s.peak_boxes)} retakan · ${fmtPercent(s.max_percentage)} area`
                );
            }

            if ($("videoResults")) {
                $("videoResults").hidden = false;
                $("videoResults").scrollIntoView({ behavior: "smooth", block: "start" });
            }

            setStatus(
                "videoStatus",
                `Analisis video selesai dalam ${s.processing_time_s} detik (${fmtNumber(s.analyzed_frames)} frame diproses).`,
                "success"
            );

            videoProcessing = false;
            updateVideoBtn();
        } catch (err) {
            setStatus("videoStatus", err.message || "Gagal memproses video.", "error");
            videoProcessing = false;
            updateVideoBtn();
        }
    }

    $("analyzeVideoBtn")?.addEventListener("click", async () => {
        if (videoProcessing || !selectedVideoFile) return;

        if (videoPollTimer) {
            clearTimeout(videoPollTimer);
            videoPollTimer = null;
        }

        const form = new FormData();
        form.append("video", selectedVideoFile);
        form.append("percentile", $("videoPercentile")?.value || "97");
        form.append("min_area", $("videoMinArea")?.value || "25");
        form.append("min_response", $("videoSensitivity")?.value || "18");
        form.append(
            "roi_top",
            String((Number($("videoRoiTop")?.value || 42) / 100).toFixed(2))
        );
        form.append("use_roi", $("videoUseRoi")?.checked ? "true" : "false");
        form.append("draw_boxes", $("videoDrawBoxes")?.checked ? "true" : "false");

        videoProcessing = true;
        updateVideoBtn();
        setText("analyzeVideoBtn", "Mengunggah & Memproses...");
        if ($("videoResults")) $("videoResults").hidden = true;
        if ($("videoProgressPanel")) $("videoProgressPanel").hidden = false;
        setText("videoProgressPct", "5%");
        setText("videoProgressStage", "Mengunggah video ke server...");
        if ($("videoProgressBar")) $("videoProgressBar").style.width = "5%";
        clearStatus("videoStatus");

        try {
            const res = await fetch("/api/video/analyze", { method: "POST", body: form });
            const data = await res.json();
            if (!res.ok || !data.success) {
                throw new Error(data.error || "Gagal memulai analisis video.");
            }
            pollVideoJob(data.job_id);
        } catch (err) {
            setStatus("videoStatus", err.message || "Gagal mengunggah video.", "error");
            if ($("videoProgressPanel")) $("videoProgressPanel").hidden = true;
            videoProcessing = false;
            updateVideoBtn();
        }
    });

    // ======================================
    // 5. MODUL REAL-TIME KAMERA
    // ======================================

    let cameraStream = null;
    let cameraActive = false;
    let cameraInFlight = false;
    let cameraLoopTimer = null;
    let lastFrameTick = 0;
    let smoothedFps = 0;
    let lastAnnotatedDataUrl = null;

    $("camPercentile")?.addEventListener("input", e => setText("camPercentileValue", e.target.value));
    $("camSensitivity")?.addEventListener("input", e => setText("camSensitivityValue", e.target.value));
    $("camRoiTop")?.addEventListener("input", e => setText("camRoiTopValue", e.target.value + "%"));

    async function refreshCameraList() {
        if (!navigator.mediaDevices?.enumerateDevices) return;
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const cams = devices.filter(d => d.kind === "videoinput");
            const select = $("cameraSelect");
            if (!select) return;
            const current = select.value;
            select.replaceChildren();

            const defOpt = document.createElement("option");
            defOpt.value = "";
            defOpt.textContent = cams.length
                ? "Kamera Default (Otomatis)"
                : "Kamera Belum Terdeteksi";
            select.appendChild(defOpt);

            cams.forEach((cam, idx) => {
                const opt = document.createElement("option");
                opt.value = cam.deviceId;
                opt.textContent = cam.label || `Kamera ${idx + 1}`;
                select.appendChild(opt);
            });

            if (current) select.value = current;
        } catch {
            // Izin perangkat mungkin belum diberikan
        }
    }

    function setLiveIndicator(active, label) {
        const badge = $("liveBadge");
        if (badge) badge.classList.toggle("active", active);
        setText("liveBadgeText", label);
    }

    function stopCamera() {
        cameraActive = false;
        cameraInFlight = false;
        if (cameraLoopTimer) {
            clearTimeout(cameraLoopTimer);
            cameraLoopTimer = null;
        }
        if (cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            cameraStream = null;
        }

        const rawVideo = $("cameraRawVideo");
        if (rawVideo) rawVideo.srcObject = null;

        if ($("cameraAnnotatedFeed")) $("cameraAnnotatedFeed").hidden = true;
        if ($("cameraEmptyState")) $("cameraEmptyState").hidden = false;

        if ($("startCameraBtn")) $("startCameraBtn").disabled = false;
        if ($("stopCameraBtn")) $("stopCameraBtn").disabled = true;
        if ($("snapshotCameraBtn")) $("snapshotCameraBtn").disabled = true;

        setLiveIndicator(false, "Kamera Nonaktif");
        setText("camFpsPill", "0.0 FPS");
        setText("camLatencyPill", "0 ms");
    }

    function scheduleNextFrame(delayMs = 45) {
        if (!cameraActive) return;
        cameraLoopTimer = setTimeout(captureAndDetectFrame, delayMs);
    }

    async function captureAndDetectFrame() {
        if (!cameraActive || cameraInFlight) return;

        if (document.visibilityState === "hidden") {
            scheduleNextFrame(350);
            return;
        }

        const rawVideo = $("cameraRawVideo");
        const canvas = $("cameraCaptureCanvas");
        if (!rawVideo || !canvas || rawVideo.readyState < 2) {
            scheduleNextFrame(120);
            return;
        }

        const vw = rawVideo.videoWidth || 640;
        const vh = rawVideo.videoHeight || 480;
        const targetW = Math.min(640, vw);
        const targetH = Math.round(vh * (targetW / vw));

        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        ctx.drawImage(rawVideo, 0, 0, targetW, targetH);

        cameraInFlight = true;
        canvas.toBlob(
            async blob => {
                if (!blob || !cameraActive) {
                    cameraInFlight = false;
                    return;
                }

                const form = new FormData();
                form.append("frame", blob, "frame.jpg");
                form.append("percentile", $("camPercentile")?.value || "97");
                form.append("min_area", "25");
                form.append("min_response", $("camSensitivity")?.value || "18");
                form.append(
                    "roi_top",
                    String((Number($("camRoiTop")?.value || 40) / 100).toFixed(2))
                );
                form.append("use_roi", $("camUseRoi")?.checked ? "true" : "false");
                form.append("draw_boxes", $("camDrawBoxes")?.checked ? "true" : "false");

                try {
                    const res = await fetch("/api/detect_frame", {
                        method: "POST",
                        body: form,
                    });
                    const data = await res.json();
                    if (!cameraActive) return;

                    if (res.ok && data.success) {
                        const feed = $("cameraAnnotatedFeed");
                        if (feed) {
                            feed.src = data.frame;
                            feed.hidden = false;
                        }
                        if ($("cameraEmptyState")) $("cameraEmptyState").hidden = true;
                        lastAnnotatedDataUrl = data.frame;
                        if ($("snapshotCameraBtn")) $("snapshotCameraBtn").disabled = false;

                        const now = performance.now();
                        if (lastFrameTick > 0) {
                            const instFps = 1000 / Math.max(1, now - lastFrameTick);
                            smoothedFps = smoothedFps
                                ? smoothedFps * 0.7 + instFps * 0.3
                                : instFps;
                        }
                        lastFrameTick = now;

                        const s = data.stats;
                        setText("camFpsPill", smoothedFps.toFixed(1) + " FPS");
                        setText("camLatencyPill", s.processing_ms + " ms");
                        setText("camBoxesCount", fmtNumber(s.jumlah_retakan));
                        setText("camPixels", fmtNumber(s.pixels) + " px");
                        setText("camPercent", fmtPercent(s.percentage));
                        setText("camLatency", s.processing_ms + " ms");

                        renderSeverityCard(
                            "camSeverityPanel",
                            "camSeverityLabel",
                            "camSeverityPercent",
                            "camSeverityProgress",
                            "camSeverityDesc",
                            s
                        );

                        renderBoxesTable(
                            "camBoxesBody",
                            s.boxes,
                            "Tidak ada retakan terdeteksi pada frame saat ini."
                        );
                    }
                } catch {
                    // Lewati 1 frame jika koneksi lokal sempat sibuk
                } finally {
                    cameraInFlight = false;
                    if (cameraActive) scheduleNextFrame(30);
                }
            },
            "image/jpeg",
            0.76
        );
    }

    async function startCamera() {
        if (!navigator.mediaDevices?.getUserMedia) {
            setStatus(
                "cameraStatus",
                "Browser tidak mendukung akses kamera (getUserMedia). Buka melalui http://127.0.0.1:5000 atau HTTPS.",
                "error"
            );
            return;
        }

        clearStatus("cameraStatus");
        const deviceId = $("cameraSelect")?.value;
        const constraints = {
            audio: false,
            video: deviceId
                ? { deviceId: { exact: deviceId }, width: { ideal: 960 }, height: { ideal: 540 } }
                : { facingMode: { ideal: "environment" }, width: { ideal: 960 }, height: { ideal: 540 } },
        };

        try {
            if ($("startCameraBtn")) $("startCameraBtn").disabled = true;
            setStatus("cameraStatus", "Meminta izin akses kamera...");

            cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
            const rawVideo = $("cameraRawVideo");
            if (rawVideo) {
                rawVideo.srcObject = cameraStream;
                await rawVideo.play();
            }

            cameraActive = true;
            lastFrameTick = 0;
            smoothedFps = 0;

            if ($("stopCameraBtn")) $("stopCameraBtn").disabled = false;
            setLiveIndicator(true, "LIVE · Mendeteksi");
            clearStatus("cameraStatus");
            refreshCameraList();
            captureAndDetectFrame();
        } catch (err) {
            stopCamera();
            setStatus(
                "cameraStatus",
                "Tidak dapat mengakses kamera: " +
                    (err.message || "Periksa izin kamera di browser atau sambungan webcam."),
                "error"
            );
        }
    }

    $("startCameraBtn")?.addEventListener("click", startCamera);
    $("stopCameraBtn")?.addEventListener("click", stopCamera);

    $("cameraSelect")?.addEventListener("change", () => {
        if (cameraActive) {
            stopCamera();
            startCamera();
        }
    });

    $("snapshotCameraBtn")?.addEventListener("click", () => {
        if (!lastAnnotatedDataUrl) return;
        const a = document.createElement("a");
        a.href = lastAnnotatedDataUrl;
        a.download = "cracksense_live_snapshot.jpg";
        document.body.appendChild(a);
        a.click();
        a.remove();
    });

    // ======================================
    // 6. DASHBOARD EVALUASI DATASET
    // ======================================

    let cachedEvalRows = [];

    function renderAverageBars(averages) {
        const container = $("averageBars");
        if (!container) return;
        container.replaceChildren();

        [
            ["Precision", averages.precision],
            ["Recall", averages.recall],
            ["F1-Score", averages.f1_score],
            ["IoU", averages.iou],
        ].forEach(([label, value]) => {
            const row = document.createElement("div");
            row.className = "bar-row";

            const head = document.createElement("div");
            head.className = "bar-label";
            const s = document.createElement("span");
            s.textContent = label;
            const b = document.createElement("strong");
            b.className = "tabular";
            b.textContent = fmtPercent(value);
            head.append(s, b);

            const track = document.createElement("div");
            track.className = "bar-track";
            const fill = document.createElement("div");
            fill.className = "bar-fill";
            fill.style.width = Math.min(100, Math.max(0, value)) + "%";
            track.appendChild(fill);

            row.append(head, track);
            container.appendChild(row);
        });
    }

    function renderF1Chart(rows) {
        const container = $("f1Chart");
        if (!container) return;
        const ns = "http://www.w3.org/2000/svg";
        const svg = document.createElementNS(ns, "svg");
        svg.setAttribute("viewBox", "0 0 580 230");
        svg.setAttribute("role", "img");
        svg.setAttribute("aria-label", "Grafik F1-Score per gambar");

        const left = 44;
        const right = 560;
        const top = 16;
        const bottom = 198;

        const add = (tag, attrs) => {
            const el = document.createElementNS(ns, tag);
            Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
            svg.appendChild(el);
            return el;
        };

        [0, 25, 50, 75, 100].forEach(val => {
            const y = bottom - (val / 100) * (bottom - top);
            add("line", { x1: left, y1: y, x2: right, y2: y, stroke: "#ebe2e4" });
            const lbl = add("text", {
                x: 36,
                y: y + 4,
                "font-size": 11,
                "text-anchor": "end",
                fill: "#5a484c",
            });
            lbl.textContent = val + "%";
        });

        if (rows.length) {
            const pts = rows.map((r, i) => {
                const x =
                    rows.length === 1
                        ? (left + right) / 2
                        : left + (i / (rows.length - 1)) * (right - left);
                const y =
                    bottom - (Math.min(100, Math.max(0, r.f1_score)) / 100) * (bottom - top);
                return [x, y];
            });

            add("polyline", {
                points: pts.map(p => p.join(",")).join(" "),
                fill: "none",
                stroke: "#7a162d",
                "stroke-width": 2.6,
                "stroke-linejoin": "round",
            });

            pts.forEach(([x, y], i) => {
                const c = add("circle", { cx: x, cy: y, r: 3.5, fill: "#5c1022" });
                const title = document.createElementNS(ns, "title");
                title.textContent = `${rows[i].gambar} · F1 ${fmtPercent(rows[i].f1_score)}`;
                c.appendChild(title);
            });
        }

        container.replaceChildren(svg);
    }

    async function loadEvaluation() {
        evaluationLoading = true;
        setStatus("evaluationStatus", "Memuat hasil evaluasi dataset CrackForest...");

        try {
            const res = await fetch("/api/evaluation");
            const data = await res.json();
            if (!res.ok || !data.success) {
                throw new Error(data.error || "Gagal memuat data evaluasi.");
            }

            cachedEvalRows = data.rows || [];
            setText("evaluationCount", `${data.count} citra uji dataset CrackForest telah dievaluasi dengan Meijering V8.`);
            setText("metricPrecision", fmtPercent(data.averages.precision));
            setText("metricRecall", fmtPercent(data.averages.recall));
            setText("metricF1", fmtPercent(data.averages.f1_score));
            setText("metricIoU", fmtPercent(data.averages.iou));

            renderAverageBars(data.averages);
            renderF1Chart(cachedEvalRows);

            const tbody = $("evaluationRows");
            if (tbody) {
                tbody.replaceChildren();
                cachedEvalRows.forEach(item => {
                    const tr = document.createElement("tr");
                    [
                        item.gambar,
                        fmtPercent(item.precision),
                        fmtPercent(item.recall),
                        fmtPercent(item.f1_score),
                        fmtPercent(item.iou),
                    ].forEach(val => {
                        const td = document.createElement("td");
                        td.textContent = val;
                        tr.appendChild(td);
                    });
                    tbody.appendChild(tr);
                });
            }

            const setEvalImg = (id, filename) => {
                const stem = String(filename).replace(/\.[^.]+$/, "");
                setImage(id, "/api/evaluation/image/" + encodeURIComponent(stem));
            };

            setText("bestTitle", `${data.best.gambar} · F1 ${fmtPercent(data.best.f1)}`);
            setEvalImg("bestImage", data.best.gambar);

            setText("worstTitle", `${data.worst.gambar} · F1 ${fmtPercent(data.worst.f1)}`);
            setEvalImg("worstImage", data.worst.gambar);

            clearStatus("evaluationStatus");
            if ($("evaluationContent")) $("evaluationContent").hidden = false;
            evaluationLoaded = true;
        } catch (err) {
            setStatus("evaluationStatus", err.message || "Gagal memuat evaluasi.", "error");
        } finally {
            evaluationLoading = false;
        }
    }

    $("downloadCSV")?.addEventListener("click", () => {
        if (!cachedEvalRows.length) return;
        const header = ["gambar", "precision", "recall", "f1_score", "iou"];
        const lines = [
            header.join(","),
            ...cachedEvalRows.map(r =>
                [r.gambar, r.precision, r.recall, r.f1_score, r.iou].join(",")
            ),
        ];
        const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "cracksense_evaluasi_crackforest.csv";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
    });

    // Inisialisasi awal
    navigate();
});
