import { useState } from "react";
import { useTranslation } from "react-i18next";
import { CROP_PRESETS, UI_STRINGS } from "../constants";

export default function SmartLeafScannerPanel({
  language,
  selectedCrop,
  onSelectedCropChange,
  onScan,
  loading,
  error,
  scanResult,
}) {
  const [imageFiles, setImageFiles] = useState([]);
  const [previewUrls, setPreviewUrls] = useState([]);
  const [dragActive, setDragActive] = useState(false);

  const { t } = useTranslation();
  const strings = UI_STRINGS[language] || UI_STRINGS.en;
  const scannerT = strings.scannerPage || UI_STRINGS.en.scannerPage;

  const selectFiles = (fileList) => {
    const valid = Array.from(fileList || [])
      .filter((f) => f && f.type.startsWith("image/"))
      .slice(0, 3);
    if (valid.length === 0) return;
    setImageFiles(valid);
    setPreviewUrls(valid.map((f) => URL.createObjectURL(f)));
  };

  return (
    <section className="panel-card scanner-shell">
      <div className="section-head">
        <div>
          <h2>{scannerT.title}</h2>
          <p className="muted">
            {scannerT.subtitle}
          </p>
        </div>
      </div>

      <div className="controls-grid">
        <div className="field">
          <label htmlFor="scan-crop">{t("chat.crop")}</label>
          <select
            id="scan-crop"
            value={selectedCrop || "Paddy (Rice)"}
            onChange={(e) => {
              const val = e.target.value;
              if (onSelectedCropChange) onSelectedCropChange(val);
            }}
          >
            {CROP_PRESETS.map((c) => (
              <option key={c.value} value={c.value}>
                {c.icon} {c.label}
              </option>
            ))}
          </select>
        </div>

      </div>

      {/* Hidden Inputs for Camera vs File Upload */}
      <input
        id="camera-capture-input"
        type="file"
        accept="image/*"
        capture="environment"
        style={{ display: "none" }}
        onChange={(e) => selectFiles(e.target.files)}
      />
      <input
        id="file-browse-input"
        type="file"
        accept="image/*"
        multiple
        style={{ display: "none" }}
        onChange={(e) => selectFiles(e.target.files)}
      />

      {/* Action Buttons: Camera vs File Browse */}
      <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", marginBottom: "12px" }}>
        <button
          type="button"
          className="primary-btn"
          style={{ display: "flex", alignItems: "center", gap: "8px", flex: 1, minWidth: "180px", justifyContent: "center" }}
          onClick={() => document.getElementById("camera-capture-input")?.click()}
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
            <circle cx="12" cy="13" r="4" />
          </svg>
          <strong>{scannerT.takePhoto}</strong>
        </button>

        <button
          type="button"
          className="secondary-btn"
          style={{ display: "flex", alignItems: "center", gap: "8px", flex: 1, minWidth: "180px", justifyContent: "center" }}
          onClick={() => document.getElementById("file-browse-input")?.click()}
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
          <span>{scannerT.uploadFile}</span>
        </button>
      </div>

      <div
        className={`dropzone ${dragActive ? "drag-active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          selectFiles(e.dataTransfer.files);
        }}
      >
        <input
          id="smart-leaf-upload"
          type="file"
          accept="image/*"
          multiple
          onChange={(e) => selectFiles(e.target.files)}
        />

        {previewUrls.length > 0 ? (
          <div className="preview-wrap">
            <div className="multi-preview-row">
              {previewUrls.map((url, idx) => (
                <img key={idx} src={url} alt={`Leaf angle ${idx + 1}`} />
              ))}
            </div>
            <div className="preview-actions">
              <span className="file-name">
                {t("simple.photos", { count: imageFiles.length })}
              </span>
              <div style={{ display: "flex", gap: "8px" }}>
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => document.getElementById("camera-capture-input")?.click()}
                >
                  📷 {scannerT.takePhoto}
                </button>
                <label htmlFor="smart-leaf-upload" className="secondary-btn">
                  📁 {scannerT.retake}
                </label>
              </div>
            </div>
          </div>
        ) : (
          <label htmlFor="smart-leaf-upload" className="dropzone-prompt">
            <div className="upload-icon-circle" aria-hidden="true">
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                <circle cx="12" cy="13" r="4" />
              </svg>
            </div>
            <strong>{scannerT.tapPrompt}</strong>
          </label>
        )}
      </div>

      <div className="submit-row">
        <button
          type="button"
          className="primary-btn full-btn"
          disabled={loading || imageFiles.length === 0}
          onClick={() => onScan(imageFiles)}
        >
          {loading ? t("chat.checking") : strings.scanCta}
        </button>
      </div>

      {error ? <p className="error-banner">{error}</p> : null}

      {scanResult?.image_quality?.warnings.length > 0 ? (
        <div className="quality-card">
          <ul>{scanResult.image_quality.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
        </div>
      ) : null}
    </section>
  );
}
