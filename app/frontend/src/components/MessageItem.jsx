import React, { useState, useMemo } from 'react';
import {
  Bot,
  User,
  Sprout,
  Layers,
  Film,
  CheckCircle,
  AlertTriangle,
  Volume2,
  ChevronRight,
  ChevronDown,
  ChevronUp,
  Info,
  Crosshair,
  ShieldCheck,
  AlertOctagon,
  Image as ImageIcon,
  ExternalLink
} from 'lucide-react';

function renderFormattedInline(str) {
  if (!str) return null;
  const parts = [];
  const regex = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let lastIdx = 0;
  let match;
  while ((match = regex.exec(str)) !== null) {
    if (match.index > lastIdx) {
      parts.push(str.substring(lastIdx, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(<strong key={match.index}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('*') && token.endsWith('*')) {
      parts.push(<em key={match.index}>{token.slice(1, -1)}</em>);
    }
    lastIdx = regex.lastIndex;
  }
  if (lastIdx < str.length) {
    parts.push(str.substring(lastIdx));
  }
  return parts;
}

function renderFormattedParagraph(paragraph) {
  if (!paragraph) return null;
  const lines = paragraph.split('\n').filter(line => line.trim().length > 0);
  const bulletLines = [];
  const renderedElements = [];

  const flushBullets = () => {
    if (bulletLines.length > 0) {
      renderedElements.push(
        <ul key={`ul-${renderedElements.length}`} className="simple-bullet-list assistant-text-bullets">
          {bulletLines.map((bText, bIdx) => (
            <li key={bIdx}>
              <span>{renderFormattedInline(bText)}</span>
            </li>
          ))}
        </ul>
      );
      bulletLines.length = 0;
    }
  };

  lines.forEach((line, lIdx) => {
    const trimmed = line.trim();
    if (trimmed.startsWith('•') || trimmed.startsWith('-') || trimmed.startsWith('* ')) {
      const cleanBullet = trimmed.replace(/^[•\-\*]\s*/, '');
      bulletLines.push(cleanBullet);
    } else {
      flushBullets();
      renderedElements.push(
        <div key={`p-${lIdx}`} className="assistant-text-line">
          {renderFormattedInline(trimmed)}
        </div>
      );
    }
  });
  flushBullets();

  return renderedElements;
}

const MessageItem = React.forwardRef(function MessageItem(
  { message, onOpenFramesModal, onInspectTelemetry },
  ref
) {
  const [showDetectionsList, setShowDetectionsList] = useState(true);
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div ref={ref} className="message-wrapper user animate-slide-up">
        <div className="message-bubble user-bubble">
          {/* Attached Media Previews */}
          {message.media && (
            <div className="user-media-preview">
              {message.media.type === 'image' && (
                <div className="media-image-frame">
                  <img src={message.media.url} alt="Uploaded crop" className="chat-img-thumb" />
                </div>
              )}
              {message.media.type === 'video' && (
                <div className="media-video-frame">
                  <video src={message.media.url} controls className="chat-video-player" />
                </div>
              )}
              {message.media.type === 'audio' && (
                <div className="media-audio-chip">
                  <Volume2 size={16} color="var(--primary-emerald)" />
                  <audio src={message.media.url} controls className="chat-audio-player" />
                </div>
              )}
            </div>
          )}

          {/* User query text */}
          {message.text && (
            <p className="user-text-content">
              {typeof message.text === 'string' ? message.text : (message.text?.text || message.text?.message || '')}
            </p>
          )}

          <div className="message-timestamp">
            {typeof message.timestamp === 'string' ? message.timestamp : new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </div>
        </div>
        <div className="message-avatar user-avatar">
          <User size={18} />
        </div>
      </div>
    );
  }

  // AI Assistant Message
  const data = message.data || {};
  const model1 = data.model1;
  const videoInference = data.video_inference;
  const model2 = data.model2 || videoInference?.model2 || model1?.model2;
  const model3 = data.model3;
  const model3_1 = data.model3_1;
  const cobFillAnalysis = data.cob_fill_analysis;
  const selectedModels = data.selected_models || data.router?.selected_models || [];
  const routerData = data.router;
  const annotatedPreviewUrl = data.annotated_preview_url || cobFillAnalysis?.annotated_preview_url || model3_1?.annotated_preview_url || model3?.annotated_preview_url || model2?.annotated_preview_url;
  const originalPreviewUrl = data.original_image_url || cobFillAnalysis?.original_preview_url || model3_1?.original_preview_url || model3?.original_preview_url;
  const treatmentData = data.treatment || data.knowledge?.treatment || data.knowledge?.structured_data?.treatment || model2?.treatment;

  // Instruction-driven visible card policy
  const visibleCards = data.visible_cards || routerData?.visible_cards || (() => {
    const rawIntent = (typeof routerData?.intent === 'string' ? routerData.intent : (routerData?.intent?.name || '')).toLowerCase();
    if (rawIntent === 'plant_identification' || rawIntent === 'identify_crop') {
      return { crop: true, disease: false, treatment: false };
    }
    if (rawIntent === 'disease_identification' || rawIntent === 'identify_disease') {
      return { crop: true, disease: true, treatment: false };
    }
    if (rawIntent === 'general_plant_information' || rawIntent === 'general_plant_info') {
      return { crop: true, disease: false, treatment: false };
    }
    if (rawIntent === 'unknown' || rawIntent === 'unrecognized_instruction') {
      return { crop: false, disease: false, treatment: false };
    }
    return { crop: true, disease: true, treatment: true };
  })();

  const hasPlantResult = Boolean(
    model1 && visibleCards.crop !== false
  ) || Boolean(videoInference);
  const hasModel3Result = Boolean(model3);
  const hasModel3_1Result = Boolean(model3_1);
  const hasCobFillResult = Boolean(cobFillAnalysis);
  const rawCrop = videoInference?.predicted_crop || model1?.predicted_crop || model1?.predicted_label;
  const formatCropDisplay = (raw) => {
    if (!raw) return '';
    const str = typeof raw === 'string' ? raw : (raw?.name || raw?.label || raw?.crop || String(raw));
    const clean = str.trim().toLowerCase();
    if (clean === 'capsicum' || clean === 'bellpepper' || clean === 'bell_pepper') {
      return 'Bell Pepper';
    }
    if (clean === 'french_bean' || clean === 'bean') {
      return 'French Bean';
    }
    if (clean === 'cherry_tomato') {
      return 'Cherry Tomato';
    }
    return clean.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  };
  const cropName = formatCropDisplay(rawCrop);
  const cropConfidence = videoInference ? videoInference.confidence : model1?.confidence;
  const cropConfidencePct = typeof cropConfidence === 'number' ? (cropConfidence * 100).toFixed(1) : (typeof cropConfidence === 'string' ? cropConfidence : null);

  const reasonCode = model1?.reason_code || videoInference?.reason_code;
  const cropStatus = model1?.crop_status || videoInference?.crop_status;
  const isValidationRejected = (model1?.validation && model1.validation.valid === false) || model1?.status === 'rejected';
  const isUnsupportedCrop = cropStatus === 'unsupported_crop' || reasonCode === 'unsupported_crop';
  const isUncertainCrop = cropStatus === 'uncertain_crop' || reasonCode === 'uncertain_crop';
  const isSafeguardTriggered = isValidationRejected || isUnsupportedCrop || isUncertainCrop;

  const hasDiseaseModel = Boolean(model2 && model2.status && model2.status !== 'not_applicable' && model2.status !== 'not_connected' && !isSafeguardTriggered);
  const isUncertain = model2?.status === 'uncertain';
  const hasDisease = !isUncertain && Boolean(model2?.has_disease || (model2?.detections && model2.detections.length > 0));
  const rawDiseaseName = model2?.primary_disease || (hasDisease ? 'Disease Detected' : isUncertain ? 'Inconclusive — verify image' : 'No disease detected');
  const diseaseName = typeof rawDiseaseName === 'string'
    ? rawDiseaseName
    : (rawDiseaseName?.name || rawDiseaseName?.label || rawDiseaseName?.disease || (hasDisease ? 'Disease Detected' : isUncertain ? 'Inconclusive — verify image' : 'No disease detected'));
  const diseaseConfidence = model2?.confidence;
  const diseaseConfidencePct = typeof diseaseConfidence === 'number'
    ? (diseaseConfidence * 100).toFixed(1)
    : (typeof model2?.percentage === 'string' || typeof model2?.percentage === 'number' ? String(model2.percentage) : '—');
  const lesionsCount = typeof model2?.detections_count === 'number'
    ? model2.detections_count
    : (Array.isArray(model2?.detections) ? model2.detections.length : 0);

  // Group detections by disease if multiple
  const diseaseGroups = useMemo(() => {
    if (!model2?.detections || !Array.isArray(model2.detections) || model2.detections.length === 0) return [];
    const groups = {};
    model2.detections.forEach((det) => {
      const rawLabel = det.disease_label || det.disease || 'Unknown Disease';
      const label = typeof rawLabel === 'string' ? rawLabel : (rawLabel?.name || rawLabel?.label || 'Unknown Disease');
      if (!groups[label]) {
        groups[label] = {
          name: label,
          count: 0,
          maxConfidence: 0,
        };
      }
      groups[label].count += 1;
      const detConf = typeof det.confidence === 'number' ? det.confidence : 0;
      if (detConf > groups[label].maxConfidence) {
        groups[label].maxConfidence = detConf;
      }
    });
    return Object.values(groups);
  }, [model2]);

  const isTreatmentCardRendered = Boolean(
    visibleCards.treatment !== false &&
    treatmentData &&
    (hasDisease || (treatmentData.has_treatment && !isUncertain)) &&
    !isSafeguardTriggered
  );

  const treatmentHeading = useMemo(() => {
    if (!treatmentData) return '';
    const rawD = treatmentData.disease_name || diseaseName;
    if (!rawD || rawD === 'Disease Detected' || rawD === 'Inconclusive — verify image' || rawD === 'No disease detected') {
      return '';
    }
    let cleanD = typeof rawD === 'string' ? rawD : (rawD?.name || rawD?.label || String(rawD));
    if (!treatmentData.crop) {
      for (const pfx of ['Tomato ', 'Potato ', 'Apple ', 'Grape ', 'Corn ', 'Cucumber ', 'Pepper ', 'Bell Pepper ', 'Bean ', 'French Bean ', 'Cherry ']) {
        if (cleanD.startsWith(pfx)) {
          cleanD = cleanD.slice(pfx.length).trim();
          break;
        }
      }
    }
    const cropSuffix = treatmentData.crop ? ` ON ${formatCropDisplay(treatmentData.crop).toUpperCase()}` : '';
    return `${cleanD.toUpperCase()}${cropSuffix}`;
  }, [treatmentData, diseaseName]);

  return (
    <div ref={ref} className="message-wrapper assistant animate-slide-up">
      <div className="message-avatar assistant-avatar">
        <Bot size={20} color="var(--primary-emerald)" />
      </div>

      <div className="message-bubble assistant-bubble">
        {/* Header / Router Intent & Active Models Pills */}
        <div className="assistant-header-row">
          <span className="brand-name-tag">ALEXA FARMS AI</span>
          <div className="header-badges-group">
            {Array.isArray(selectedModels) && selectedModels.map((mName, idx) => (
              <span key={idx} className="model-selected-badge" title="Model Selected by Query Router">
                {mName}
              </span>
            ))}
            {routerData && routerData.intent && (
              <span className="intent-badge" title="Query Router Intent">
                Intent: {typeof routerData.intent === 'string' ? routerData.intent : (routerData.intent?.name || 'unknown')}
              </span>
            )}
          </div>
        </div>

        {/* ========================================================
            SAFEGUARD ALERT / REJECTION CARD or SECTION 1 PLANT ID
            ======================================================== */}
        {isSafeguardTriggered ? (
          <div className={`safeguard-rejection-card ${isUnsupportedCrop ? 'unsupported' : isUncertainCrop ? 'uncertain' : 'rejected'}`}>
            <div className="model-card-header">
              <div className="model-badge-row">
                {isUnsupportedCrop || isUncertainCrop ? (
                  <AlertTriangle size={18} color="#f59e0b" />
                ) : (
                  <AlertOctagon size={18} color="#f43f5e" />
                )}
                <span className="model-title" style={{ color: isUnsupportedCrop || isUncertainCrop ? '#fbbf24' : '#fb7185' }}>
                  {isUnsupportedCrop
                    ? 'UNSUPPORTED CROP'
                    : isUncertainCrop
                      ? 'UNCERTAIN CROP'
                      : reasonCode === 'blurry_image'
                        ? 'BLURRY PHOTO DETECTED'
                        : reasonCode === 'low_visibility'
                          ? 'LOW VISIBILITY / POOR LIGHTING'
                          : reasonCode === 'non_plant_image'
                            ? 'NON-PLANT IMAGE'
                            : reasonCode === 'invalid_file'
                              ? 'INVALID FILE FORMAT'
                              : 'IMAGE VALIDATION REJECTED'}
                </span>
              </div>
              <span className={`safeguard-badge ${isUnsupportedCrop ? 'badge-unsupported' : isUncertainCrop ? 'badge-uncertain' : 'badge-rejected'}`}>
                {isUnsupportedCrop
                  ? 'Unsupported Crop'
                  : isUncertainCrop
                    ? 'Uncertain Crop'
                    : reasonCode === 'non_plant_image'
                      ? 'Non-Plant Image'
                      : reasonCode || cropStatus || 'Rejected'}
              </span>
            </div>

            <div className="safeguard-message-box">
              <p>{model1?.message || model1?.reason || 'Image could not be verified for disease diagnosis.'}</p>
            </div>

            <div className="safeguard-action-row">
              <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                Disease diagnosis is withheld to protect crops from incorrect treatments.
              </span>
              <button
                className="btn-replace-image"
                onClick={() => {
                  const cameraBtn = document.getElementById('composer-camera-btn');
                  if (cameraBtn) cameraBtn.click();
                }}
                title="Upload or capture a new photo"
              >
                <ImageIcon size={14} />
                <span>Replace Image</span>
              </button>
            </div>
          </div>
        ) : visibleCards.crop !== false && hasPlantResult && (
          <div className="model-card model1-card">
            <div className="model-card-header">
              <div className="model-badge-row">
                <Sprout size={16} color="var(--primary-emerald)" />
                <span className="model-title">PLANT IDENTIFICATION</span>
              </div>
              {(model1?.status === 'unavailable' || videoInference?.status === 'unavailable' || model1?.status === 'error' || videoInference?.status === 'error') && (
                <span style={{
                  fontSize: '0.72rem',
                  color: (model1?.status === 'error' || videoInference?.status === 'error') ? '#f43f5e' : '#f59e0b',
                  padding: '2px 6px',
                  background: (model1?.status === 'error' || videoInference?.status === 'error') ? 'rgba(244, 63, 94, 0.1)' : 'rgba(245, 158, 11, 0.1)',
                  borderRadius: '4px'
                }}>
                  {(model1?.status === 'error' || videoInference?.status === 'error') ? 'Inference Error' : 'Checkpoint Missing'}
                </span>
              )}
            </div>

            <div className="model-card-body">
              {(model1?.status === 'unavailable' || videoInference?.status === 'unavailable' || model1?.status === 'error' || videoInference?.status === 'error') ? (
                <div className="result-field-group">
                  <div className="result-field-row">
                    <span className="result-field-value" style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>
                      {(() => {
                        const plantMsg = videoInference?.message || model1?.message;
                        if (typeof plantMsg === 'string' && plantMsg.trim()) return plantMsg;
                        if (plantMsg && typeof plantMsg === 'object') {
                          return plantMsg.detail || plantMsg.message || plantMsg.reason || 'Vision model checkpoint not mounted on this server instance.';
                        }
                        return 'Vision model checkpoint not mounted on this server instance.';
                      })()}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="result-field-group">
                  <div className="result-field-row">
                    <span className="result-field-label">Crop:</span>
                    <span className="result-field-value plant-highlight">{cropName || 'Unknown'}</span>
                  </div>
                  {cropConfidencePct && (
                    <div className="result-field-row">
                      <span className="result-field-label">Confidence:</span>
                      <span className="result-field-value">{cropConfidencePct}%</span>
                    </div>
                  )}
                  {model1?.warning && (
                    <div className="safeguard-warning-callout">
                      <Info size={15} color="#fbbf24" style={{ flexShrink: 0, marginTop: '2px' }} />
                      <span>{model1.warning}</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* ========================================================
            SECTION 2: 🦠 DISEASE DETECTION (Model 2)
            ======================================================== */}
        {visibleCards.disease !== false && hasDiseaseModel && (
          <div className={`model-card model2-card ${hasDisease ? 'disease-detected' : isUncertain ? 'uncertain' : 'healthy'}`}>
            <div className="model-card-header">
              <div className="model-badge-row">
                <Layers size={16} color={hasDisease ? '#f43f5e' : isUncertain ? '#f59e0b' : 'var(--primary-emerald)'} />
                <span className="model-title">DISEASE DETECTION</span>
              </div>
              {isUncertain && (
                <span style={{
                  fontSize: '0.72rem',
                  color: '#f59e0b',
                  padding: '2px 6px',
                  background: 'rgba(245, 158, 11, 0.1)',
                  borderRadius: '4px',
                  fontWeight: 600
                }}>
                  Inconclusive
                </span>
              )}
            </div>

            <div className="model-card-body">
              {hasDisease ? (
                <div className="result-field-group">
                  <div className="result-field-row">
                    <span className="result-field-label">Disease:</span>
                    <span className="result-field-value disease-highlight">{diseaseName}</span>
                  </div>
                  {diseaseConfidencePct && (
                    <div className="result-field-row">
                      <span className="result-field-label">Confidence:</span>
                      <span className="result-field-value">{diseaseConfidencePct}%</span>
                    </div>
                  )}
                </div>
              ) : isUncertain ? (
                <div className="result-field-group">
                  <div className="result-field-row">
                    <span className="result-field-label">Disease:</span>
                    <span className="result-field-value" style={{ color: '#f59e0b' }}>Inconclusive — verify image</span>
                  </div>
                  {diseaseConfidencePct && diseaseConfidencePct !== 'N/A' && (
                    <div className="result-field-row">
                      <span className="result-field-label">Confidence:</span>
                      <span className="result-field-value">{diseaseConfidencePct}%</span>
                    </div>
                  )}
                  {model2?.message && (
                    <div className="result-field-row" style={{ marginTop: '4px' }}>
                      <span className="result-field-value" style={{ color: 'var(--text-muted)', fontSize: '0.82rem', fontWeight: 400 }}>
                        {typeof model2.message === 'string' ? model2.message : (model2.message?.message || model2.message?.detail || '')}
                      </span>
                    </div>
                  )}
                </div>
              ) : (
                <div className="result-field-group">
                  <div className="result-field-row">
                    <span className="result-field-label">Disease:</span>
                    <span className="result-field-value text-emerald">No disease detected</span>
                  </div>
                  {diseaseConfidencePct && (
                    <div className="result-field-row">
                      <span className="result-field-label">Confidence:</span>
                      <span className="result-field-value">{diseaseConfidencePct}%</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* ========================================================
            SECTION 2.5: 💊 SIMPLIFIED TREATMENT & CURE (5 SECTIONS)
            ======================================================== */}
        {isTreatmentCardRendered && (
          <div className={`model-card treatment-card-simple curability-${treatmentData.curability_badge || 'manageable'}`}>
            <div className="model-card-header">
              <div className="model-badge-row">
                <ShieldCheck size={16} color={
                  treatmentData.curability_badge === 'curable' ? '#10b981' :
                    treatmentData.curability_badge === 'no_cure' ? '#f43f5e' : '#f59e0b'
                } />
                <span className="model-title">
                  {treatmentHeading ? `TREATMENT & CURE: ${treatmentHeading}` : 'TREATMENT & CURE'}
                </span>
              </div>
            </div>

            <div className="model-card-body treatment-simple-body">
              {/* Optional note when crop is not specified */}
              {!treatmentData.crop && (
                <div className="treatment-crop-disclaimer">
                  <span>*(Note: Recommendations can vary by host crop. If treating a specific plant, please specify the crop name.)*</span>
                </div>
              )}

              {/* 1. Curable? */}
              <div className="treatment-simple-section curable-section">
                <span className="simple-section-title">1. Curable?</span>
                <div className="curable-row-content">
                  <span className={`curable-pill pill-${treatmentData.curability_badge || 'manageable'}`}>
                    {treatmentData.curable_simple || (
                      treatmentData.can_it_be_cured === 'curable' ? 'Yes' :
                        treatmentData.can_it_be_cured === 'no established cure' ? 'No established cure' :
                          'Manageable'
                    )}
                  </span>
                  <span className="curable-reason-text">
                    {treatmentData.curable_reason || treatmentData.curability_description}
                  </span>
                </div>
              </div>

              {/* 2. Cure / Treatment */}
              {((Array.isArray(treatmentData.cure_treatment) && treatmentData.cure_treatment.length > 0) ||
                (Array.isArray(treatmentData.immediate_actions) && treatmentData.immediate_actions.length > 0)) && (
                  <div className="treatment-simple-section">
                    <span className="simple-section-title">2. Cure / Treatment</span>
                    <ul className="simple-bullet-list treatment-bullets">
                      {(Array.isArray(treatmentData.cure_treatment) && treatmentData.cure_treatment.length > 0
                        ? treatmentData.cure_treatment
                        : treatmentData.immediate_actions
                      ).slice(0, 4).map((item, idx) => (
                        <li key={idx}>
                          <span>{typeof item === 'string' ? item : (item?.statement || item?.practice || String(item))}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

              {/* 3. Precautions */}
              {Array.isArray(treatmentData.precautions || treatmentData.application_precautions) && (
                (treatmentData.precautions || treatmentData.application_precautions).length > 0
              ) && (
                  <div className="treatment-simple-section">
                    <span className="simple-section-title">3. Precautions</span>
                    <ul className="simple-bullet-list precautions-bullets">
                      {(treatmentData.precautions || treatmentData.application_precautions).slice(0, 3).map((item, idx) => (
                        <li key={idx}>
                          <span>{typeof item === 'string' ? item : (item?.statement || String(item))}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

              {/* 4. Prevention */}
              {Array.isArray(treatmentData.prevention) && treatmentData.prevention.length > 0 && (
                <div className="treatment-simple-section">
                  <span className="simple-section-title">4. Prevention</span>
                  <ul className="simple-bullet-list prevention-bullets">
                    {treatmentData.prevention.slice(0, 4).map((item, idx) => (
                      <li key={idx}>
                        <span>{typeof item === 'string' ? item : (item?.statement || String(item))}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* 5. Sources */}
              {Array.isArray(treatmentData.sources) && treatmentData.sources.length > 0 && (
                <div className="treatment-simple-section sources-section">
                  <span className="simple-section-title">5. Sources</span>
                  <div className="simple-sources-badges">
                    {treatmentData.sources.slice(0, 3).map((src, idx) => {
                      const titleText = src.title || src.name || src.organization || src.source_id || 'Extension Guide';
                      const targetUrl = src.url || src.url_or_doi;
                      if (targetUrl) {
                        return (
                          <a
                            key={idx}
                            href={targetUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="source-citation-badge source-citation-link"
                            title={`Open verified reference: ${titleText}`}
                          >
                            <span>{titleText}</span>
                            <ExternalLink size={10} style={{ opacity: 0.85, flexShrink: 0 }} />
                          </a>
                        );
                      }
                      return (
                        <span key={idx} className="source-citation-badge">{titleText}</span>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ========================================================
            SECTION 2.5: 🌽🍅🍎 MULTI-CROP DETECTION & COUNTING (Model 3.1)
            ======================================================== */}
        {hasModel3_1Result && (() => {
          const m31Status = model3_1.status;
          const isM31Unavailable = m31Status === 'unavailable' || m31Status === 'error' || m31Status === 'not_available';
          const isM31Invalid = m31Status === 'not_suitable_for_corn_cob_counting';
          const isM31Video = Boolean(model3_1.is_cob_video || typeof model3_1.unique_cob_count === 'number');
          const cobDets = Array.isArray(model3_1.cob_detections) ? model3_1.cob_detections : [];
          const m31Annotated = model3_1.annotated_preview_url || annotatedPreviewUrl;
          const m31Original = model3_1.original_preview_url || originalPreviewUrl;
          const countsByClass = isM31Video ? (model3_1.unique_counts_by_class || {}) : (model3_1.counts_by_class || {});
          const cobCount = Number(countsByClass.corn_cob ?? 0);
          const tomatoCount = Number(countsByClass.tomato ?? 0);
          const appleCount = Number(countsByClass.apple ?? 0);
          const activeClassCount = [cobCount > 0, tomatoCount > 0, appleCount > 0].filter(Boolean).length;
          const targetClass =
            model3_1.target_class ||
            (appleCount > 0 && cobCount === 0 && tomatoCount === 0
              ? 'apple'
              : tomatoCount > 0 && cobCount === 0 && appleCount === 0
                ? 'tomato'
                : cobCount > 0 && tomatoCount === 0 && appleCount === 0
                  ? 'corn_cob'
                  : null);
          const displayCount = isM31Video
            ? Number(
                targetClass === 'apple'
                  ? (model3_1.unique_apples ?? countsByClass.apple ?? 0)
                  : targetClass === 'tomato'
                    ? (model3_1.unique_tomatoes ?? countsByClass.tomato ?? 0)
                    : targetClass === 'corn_cob'
                      ? (model3_1.unique_corn_cobs ?? countsByClass.corn_cob ?? 0)
                      : (model3_1.unique_total_count ?? model3_1.unique_cob_count ?? 0)
              )
            : (model3_1.cob_count ?? 0);
          const m31CardTitle =
            targetClass === 'apple'
              ? 'APPLE DETECTION & COUNTING (MODEL 3.1)'
              : targetClass === 'tomato'
                ? 'TOMATO DETECTION & COUNTING (MODEL 3.1)'
                : targetClass === 'corn_cob'
                  ? 'CORN COB DETECTION & COUNTING (MODEL 3.1)'
                  : 'MULTI-CROP DETECTION & COUNTING (MODEL 3.1)';
          const m31CountLabel =
            targetClass === 'apple'
              ? (isM31Video ? 'Unique Apples Tracked' : 'Apples Detected')
              : targetClass === 'tomato'
                ? (isM31Video ? 'Unique Tomatoes Tracked' : 'Tomatoes Detected')
                : targetClass === 'corn_cob'
                  ? (isM31Video ? 'Unique Corn Cobs Tracked' : 'Corn Cobs Detected')
                  : (isM31Video ? 'Total Unique Objects Tracked' : 'Total Objects Detected');

          return (
            <div className="model-card model3-card" style={{ borderColor: 'rgba(34, 197, 94, 0.35)' }}>
              <div className="model-card-header">
                <div className="model-badge-row">
                  <Crosshair size={16} color="#22c55e" />
                  <span className="model-title">{m31CardTitle}</span>
                </div>
                <span className={`m3-status-pill ${isM31Invalid ? 'warn' : isM31Unavailable ? 'err' : 'ok'}`}>
                  {isM31Invalid
                    ? 'Input Validation Failed'
                    : isM31Unavailable
                      ? 'Unavailable'
                      : isM31Video
                        ? `Video Tracked (${model3_1.frames_processed || 0} frames)`
                        : 'YOLOX-S Detector'}
                </span>
              </div>

              <div className="model-card-body">
                {isM31Invalid || isM31Unavailable ? (
                  <div className="m3-warning-banner">
                    <AlertTriangle size={16} color="#fbbf24" style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{model3_1.suitability_reason || model3_1.message || 'Input could not be analyzed by Model 3.1.'}</span>
                  </div>
                ) : (
                  <>
                    {(m31Original || m31Annotated) && (
                      <div className="m3-visuals-section">
                        <div className={`m3-visuals-grid ${m31Original && m31Annotated && m31Original !== m31Annotated ? 'two-col' : 'one-col'}`}>
                          {m31Original && m31Annotated && m31Original !== m31Annotated && (
                            <div className="m3-img-box">
                              <div className="m3-img-label">Original Input</div>
                              <img src={m31Original} alt="Original media input" className="m3-preview-img" />
                            </div>
                          )}
                          {m31Annotated && (
                            <div className="m3-img-box">
                              <div className="m3-img-label">
                                {isM31Video ? 'Model 3.1 Tracked Preview' : `Model 3.1 Detections (${displayCount})`}
                              </div>
                              <img src={m31Annotated} alt="Model 3.1 annotated output" className="m3-preview-img" />
                            </div>
                          )}
                        </div>
                      </div>
                    )}

                    <div className="m3-metric-strip">
                      <div className="m3-kpi-card" style={{ borderColor: 'rgba(34, 197, 94, 0.35)' }}>
                        <span className="m3-kpi-label">{m31CountLabel}</span>
                        <span className="m3-kpi-value" style={{ fontSize: '1.35rem', color: '#4ade80' }}>
                          {displayCount}
                        </span>
                      </div>

                      {(!targetClass || activeClassCount > 1) && (cobCount > 0 || tomatoCount > 0 || appleCount > 0) && (
                        <>
                          {cobCount > 0 && (
                            <div className="m3-kpi-card" style={{ borderColor: 'rgba(250, 204, 21, 0.35)' }}>
                              <span className="m3-kpi-label">Corn Cobs</span>
                              <span className="m3-kpi-value" style={{ color: '#facc15' }}>{cobCount}</span>
                            </div>
                          )}
                          {tomatoCount > 0 && (
                            <div className="m3-kpi-card" style={{ borderColor: 'rgba(239, 68, 68, 0.35)' }}>
                              <span className="m3-kpi-label">Tomatoes</span>
                              <span className="m3-kpi-value" style={{ color: '#f87171' }}>{tomatoCount}</span>
                            </div>
                          )}
                          {appleCount > 0 && (
                            <div className="m3-kpi-card" style={{ borderColor: 'rgba(34, 197, 94, 0.45)' }}>
                              <span className="m3-kpi-label">Apples</span>
                              <span className="m3-kpi-value" style={{ color: '#4ade80' }}>{appleCount}</span>
                            </div>
                          )}
                        </>
                      )}

                      {!isM31Video ? (
                        <div className="m3-kpi-card">
                          <span className="m3-kpi-label">Mean Confidence</span>
                          <span className="m3-kpi-value">
                            {cobDets.length > 0 ? `${(Number(model3_1.mean_confidence || 0) * 100).toFixed(1)}%` : '—'}
                          </span>
                        </div>
                      ) : (
                        <>
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Frames Analyzed</span>
                            <span className="m3-kpi-value">
                              {model3_1.frames_processed ?? 0} ({model3_1.sample_fps ?? 3} fps)
                            </span>
                          </div>
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Occlusions Recovered</span>
                            <span className="m3-kpi-value">
                              {model3_1.tracking_summary?.re_identified_after_occlusion ?? 0}
                            </span>
                          </div>
                          {Number(model3_1.provisional_cob_count || 0) > 0 && (
                            <div className="m3-kpi-card">
                              <span className="m3-kpi-label">Unconfirmed (1-Frame)</span>
                              <span className="m3-kpi-value" style={{ color: '#fbbf24' }}>
                                {model3_1.provisional_cob_count}
                              </span>
                            </div>
                          )}
                        </>
                      )}
                    </div>

                    {!isM31Video && cobDets.length > 0 && (
                      <div style={{ marginTop: '10px', display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                        {cobDets.map((det) => {
                          const isTomato = det.class_name === 'tomato';
                          const isApple = det.class_name === 'apple';
                          const chipBg = isTomato
                            ? 'rgba(239, 68, 68, 0.14)'
                            : isApple
                              ? 'rgba(34, 197, 94, 0.16)'
                              : 'rgba(250, 204, 21, 0.12)';
                          const chipBorder = isTomato
                            ? '1px solid rgba(239, 68, 68, 0.38)'
                            : isApple
                              ? '1px solid rgba(34, 197, 94, 0.42)'
                              : '1px solid rgba(250, 204, 21, 0.38)';
                          const chipColor = isTomato ? '#fecaca' : isApple ? '#bbf7d0' : '#fef08a';
                          const fallbackLabel = isTomato ? `Tomato #${det.cob_id}` : isApple ? `Apple #${det.cob_id}` : `Cob #${det.cob_id}`;
                          return (
                            <span
                              key={`${det.class_name || 'corn_cob'}-${det.cob_id}`}
                              style={{
                                padding: '4px 10px',
                                borderRadius: '999px',
                                fontSize: '0.78rem',
                                background: chipBg,
                                border: chipBorder,
                                color: chipColor,
                              }}
                            >
                              <strong>{det.label || fallbackLabel}</strong> — {(Number(det.confidence || 0) * 100).toFixed(1)}%
                            </span>
                          );
                        })}
                      </div>
                    )}

                    {isM31Video && (
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginTop: '10px' }}>
                        {Array.isArray(model3_1.frame_results) && model3_1.frame_results.length > 0 && (
                          <button
                            className="btn-extracted-frames"
                            onClick={() => onOpenFramesModal({ ...model3_1, is_model3_1_video: true })}
                          >
                            <Film size={15} />
                            <span>Inspect Model 3.1 Tracked Frames ({model3_1.frame_results.length})</span>
                            <ChevronRight size={15} />
                          </button>
                        )}
                        {model3_1.annotated_video_url && (
                          <a
                            className="btn-extracted-frames"
                            href={model3_1.annotated_video_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            style={{ textDecoration: 'none' }}
                          >
                            <Film size={15} />
                            <span>Open Tracked Video Clip</span>
                            <ExternalLink size={14} />
                          </a>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          );
        })()}

        {/* ========================================================
            SECTION 2.5: CORN COB FILL v2 & AGRONOMIC PLANT ADVISOR
            ======================================================== */}
        {hasCobFillResult && (() => {
          const cfStatus = cobFillAnalysis.status;
          const isAssessable = Boolean(cobFillAnalysis.assessable);
          const adv = cobFillAnalysis.advisory || {};
          const cfOriginal = cobFillAnalysis.original_preview_url || originalPreviewUrl;
          const cfAnnotated = cobFillAnalysis.annotated_preview_url;
          const sev = String(adv.severity || 'info').toLowerCase();
          const sevClass = (sev === 'high' || sev === 'severe') ? 'err' : (sev === 'moderate' ? 'warn' : 'ok');

          return (
            <div className="model-card model3-card" style={{ borderColor: 'rgba(250, 204, 21, 0.4)' }}>
              <div className="model-card-header">
                <div className="model-badge-row">
                  <Crosshair size={16} color="#facc15" />
                  <span className="model-title">CORN COB FILL &amp; AGRONOMIC ADVISOR (MODEL 3 v2)</span>
                </div>
                <span className={`m3-status-pill ${!isAssessable ? 'warn' : sevClass}`}>
                  {!isAssessable ? 'Insufficient Cob Evidence' : (adv.condition_label || cfStatus)}
                </span>
              </div>

              <div className="model-card-body">
                {!isAssessable ? (
                  <div className="m3-warning-banner">
                    <AlertTriangle size={16} color="#fbbf24" style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{adv.plant_diagnosis || cobFillAnalysis.message || 'No visible corn cob region was detected for fill assessment.'}</span>
                  </div>
                ) : (
                  <>
                    {(cfOriginal || cfAnnotated) && (
                      <div className="m3-visuals-section">
                        <div className={`m3-visuals-grid ${cfOriginal && cfAnnotated && cfOriginal !== cfAnnotated ? 'two-col' : 'one-col'}`}>
                          {cfOriginal && cfAnnotated && cfOriginal !== cfAnnotated && (
                            <div className="m3-img-box">
                              <div className="m3-img-label">Original Input</div>
                              <img src={cfOriginal} alt="Original cob input" className="m3-preview-img" />
                            </div>
                          )}
                          {cfAnnotated && (
                            <div className="m3-img-box">
                              <div className="m3-img-label">
                                {cobFillAnalysis.is_video
                                  ? `Best Tracked Cob Frame (${cobFillAnalysis.assessable_frames || 0}/${cobFillAnalysis.frames_processed || 0})`
                                  : 'Filled / Empty / Diseased Overlay'}
                              </div>
                              <img src={cfAnnotated} alt="Cob fill segmentation overlay" className="m3-preview-img" />
                            </div>
                          )}
                        </div>
                        <div className="m3-legend-row">
                          <span className="m3-legend-item"><i style={{ background: '#eab308' }} /> Filled Kernels</span>
                          <span className="m3-legend-item"><i style={{ background: '#f97316' }} /> Empty / Tip-Back</span>
                          <span className="m3-legend-item"><i style={{ background: '#ef4444' }} /> Diseased / Damaged</span>
                        </div>
                      </div>
                    )}

                    {Array.isArray(cobFillAnalysis.flagged_cobs_for_removal) && cobFillAnalysis.flagged_cobs_for_removal.length > 0 && (
                      <div
                        className="mt-sm mb-sm"
                        style={{
                          padding: '0.7rem 0.85rem',
                          borderRadius: '8px',
                          background: 'rgba(239, 68, 68, 0.14)',
                          border: '1px solid rgba(239, 68, 68, 0.48)',
                          color: '#fecaca',
                          fontSize: '0.84rem',
                          lineHeight: 1.45,
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', fontWeight: 700, color: '#fca5a5', marginBottom: '0.25rem' }}>
                          <AlertTriangle size={16} color="#f87171" />
                          <span>
                            PLANT REMOVAL / ROGUING ALERT — {cobFillAnalysis.flagged_cobs_for_removal.map((f) => f.label || `Cob #${f.cob_id}`).join(', ')}
                          </span>
                        </div>
                        <div>
                          Remove &amp; isolate flagged infected cob(s)/stalk(s) in a closed bag before harvest—do not mix into healthy grain or leave rotten kernels on soil.
                        </div>
                      </div>
                    )}

                    <div className="m3-metric-strip">
                      <div className="m3-kpi-card" style={{ borderColor: 'rgba(234, 179, 8, 0.35)' }}>
                        <span className="m3-kpi-label">Filled Kernels</span>
                        <span className="m3-kpi-value" style={{ color: '#facc15' }}>
                          {Number(cobFillAnalysis.filled_pct || 0).toFixed(1)}%
                        </span>
                      </div>
                      <div className="m3-kpi-card" style={{ borderColor: 'rgba(249, 115, 22, 0.35)' }}>
                        <span className="m3-kpi-label">Empty / Missing</span>
                        <span className="m3-kpi-value" style={{ color: '#fb923c' }}>
                          {Number(cobFillAnalysis.empty_pct || 0).toFixed(1)}%
                        </span>
                      </div>
                      <div className="m3-kpi-card" style={{ borderColor: 'rgba(239, 68, 68, 0.35)' }}>
                        <span className="m3-kpi-label">Diseased / Damaged</span>
                        <span className="m3-kpi-value" style={{ color: '#f87171' }}>
                          {Number(cobFillAnalysis.diseased_pct || 0).toFixed(1)}%
                        </span>
                      </div>
                    </div>

                    {Array.isArray(cobFillAnalysis.per_cob_results) && cobFillAnalysis.per_cob_results.length > 0 && (
                      <div className="mt-sm" style={{ padding: '0.65rem 0.8rem', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)' }}>
                        <div style={{ fontWeight: 600, marginBottom: '0.45rem', fontSize: '0.84rem', color: '#e2e8f0' }}>
                          Per-Cob Breakdown ({cobFillAnalysis.per_cob_results.length} Cobs Analyzed)
                        </div>
                        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '0.5rem' }}>
                          {cobFillAnalysis.per_cob_results.map((cob) => {
                            const isDanger = Boolean(cob.remove_plant || cob.badge_tone === 'danger');
                            const isWarn = cob.badge_tone === 'warn' || cob.badge_tone === 'moderate';
                            const badgeBg = isDanger
                              ? 'rgba(239, 68, 68, 0.22)'
                              : (isWarn ? 'rgba(245, 158, 11, 0.20)' : 'rgba(34, 197, 94, 0.20)');
                            const badgeFg = isDanger ? '#fca5a5' : (isWarn ? '#fde68a' : '#86efac');
                            const borderCol = isDanger ? 'rgba(239, 68, 68, 0.45)' : 'rgba(255,255,255,0.10)';
                            return (
                              <div
                                key={cob.cob_id}
                                style={{
                                  padding: '0.5rem 0.65rem',
                                  borderRadius: '7px',
                                  background: 'rgba(15, 23, 42, 0.45)',
                                  border: `1px solid ${borderCol}`,
                                }}
                              >
                                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.3rem', gap: '0.35rem' }}>
                                  <strong style={{ fontSize: '0.83rem', color: '#f8fafc' }}>
                                    {cob.label || `Cob #${cob.cob_id}`}
                                  </strong>
                                  <span
                                    style={{
                                      fontSize: '0.70rem',
                                      fontWeight: 700,
                                      padding: '0.12rem 0.42rem',
                                      borderRadius: '999px',
                                      background: badgeBg,
                                      color: badgeFg,
                                    }}
                                  >
                                    {cob.action_tag || cob.status_badge}
                                  </span>
                                </div>
                                <div style={{ fontSize: '0.78rem', color: '#cbd5e1', display: 'flex', gap: '0.55rem', flexWrap: 'wrap' }}>
                                  <span style={{ color: '#facc15' }}>Filled: {Number(cob.filled_pct || 0).toFixed(1)}%</span>
                                  <span style={{ color: '#fb923c' }}>Empty: {Number(cob.empty_pct || 0).toFixed(1)}%</span>
                                  <span style={{ color: '#f87171' }}>Diseased: {Number(cob.diseased_pct || 0).toFixed(1)}%</span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {adv.plant_diagnosis && (
                      <div className="mt-sm" style={{ padding: '0.65rem 0.8rem', borderRadius: '8px', background: 'rgba(255,255,255,0.04)' }}>
                        <div style={{ fontWeight: 600, marginBottom: '0.25rem', fontSize: '0.84rem', color: '#e2e8f0' }}>
                          Plant &amp; Pollination Diagnosis
                        </div>
                        <div style={{ fontSize: '0.84rem', color: '#cbd5e1', lineHeight: 1.45 }}>
                          {adv.plant_diagnosis}
                        </div>
                      </div>
                    )}

                    {Array.isArray(adv.immediate_actions) && adv.immediate_actions.length > 0 && (
                      <div className="mt-sm" style={{ padding: '0.65rem 0.8rem', borderRadius: '8px', background: 'rgba(34, 197, 94, 0.08)', border: '1px solid rgba(34, 197, 94, 0.22)' }}>
                        <div style={{ fontWeight: 600, marginBottom: '0.3rem', fontSize: '0.84rem', color: '#86efac' }}>
                          Immediate Field Actions
                        </div>
                        <ul style={{ margin: 0, paddingLeft: '1.15rem', fontSize: '0.83rem', color: '#e2e8f0', lineHeight: 1.45 }}>
                          {adv.immediate_actions.map((act, idx) => (
                            <li key={idx} style={{ marginBottom: '0.2rem' }}>{act}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {Array.isArray(adv.next_season_prevention) && adv.next_season_prevention.length > 0 && (
                      <div className="mt-sm" style={{ padding: '0.65rem 0.8rem', borderRadius: '8px', background: 'rgba(59, 130, 246, 0.08)', border: '1px solid rgba(59, 130, 246, 0.22)' }}>
                        <div style={{ fontWeight: 600, marginBottom: '0.3rem', fontSize: '0.84rem', color: '#93c5fd' }}>
                          Next-Season Prevention Checklist
                        </div>
                        <ul style={{ margin: 0, paddingLeft: '1.15rem', fontSize: '0.83rem', color: '#cbd5e1', lineHeight: 1.45 }}>
                          {adv.next_season_prevention.map((tip, idx) => (
                            <li key={idx} style={{ marginBottom: '0.2rem' }}>{tip}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {adv.hinglish_summary && (
                      <div className="mt-sm" style={{ padding: '0.55rem 0.75rem', borderRadius: '8px', background: 'rgba(250, 204, 21, 0.08)', fontSize: '0.82rem', color: '#fde68a' }}>
                        <strong>Hindi/Hinglish Advisor:</strong> {adv.hinglish_summary}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          );
        })()}

        {/* ========================================================
            SECTION 3: 🌽 CORN PHENOTYPING & STRUCTURE ANALYSIS (Model 3)
            ======================================================== */}
        {hasModel3Result && (() => {
          const m3Status = model3.status;
          const isM3Unsuitable = m3Status === 'not_suitable_for_corn_phenotyping';
          const isM3Unavailable = m3Status === 'unavailable' || m3Status === 'error' || m3Status === 'not_available';
          const isM3Video = typeof model3.unique_ear_count === 'number';
          const earDets = Array.isArray(model3.ear_detections) ? model3.ear_detections : [];
          const parts = model3.plant_parts || {};
          const seedRegs = model3.seed_regions || {};
          const pathology = model3.pathology || {};
          const cobFill = model3.visible_cob_surface_fill || {};
          const m3Annotated = model3.annotated_preview_url || annotatedPreviewUrl;
          const m3Original = model3.original_preview_url || originalPreviewUrl;

          const partRows = [
            { key: 'filled_region', label: 'Filled Seed Region', data: seedRegs.filled_region, color: '#facc15', note: 'Mutually exclusive seed seg.' },
            { key: 'empty_region', label: 'Empty Seed Region', data: seedRegs.empty_region, color: '#f97316', note: 'Mutually exclusive seed seg.' },
            { key: 'underdeveloped_region', label: 'Underdeveloped Region', data: seedRegs.underdeveloped_region, color: '#a8a29e', note: 'Experimental / unreliable (low Dice)' },
            { key: 'leaf', label: 'Leaf', data: parts.leaf, color: '#10b981', note: 'Supported plant part' },
            { key: 'stem', label: 'Stem', data: parts.stem, color: '#06b6d4', note: 'Supported plant part' },
            { key: 'silk', label: 'Silk', data: parts.silk, color: '#ec4899', note: 'Supported plant part' },
            { key: 'husk', label: 'Husk', data: parts.husk, color: '#8b5cf6', note: 'Supported plant part' },
            { key: 'tassel', label: 'Tassel', data: parts.tassel, color: '#3b82f6', note: 'Supported plant part' },
            { key: 'disease_region', label: 'Disease Region', data: pathology.disease_region, color: '#ef4444', note: 'Spatial localization only (no pathogen ID)' },
            { key: 'damaged_region', label: 'Damaged Region', data: pathology.damaged_region, color: '#f59e0b', note: 'Domain-limited / low Dice in v1' },
          ].filter(r => r.data && r.data.status !== 'not_available');

          return (
            <div className={`model-card model3-card ${isM3Unsuitable ? 'unsuitable' : ''}`}>
              <div className="model-card-header">
                <div className="model-badge-row">
                  <Crosshair size={16} color={isM3Unsuitable ? '#f59e0b' : '#22c55e'} />
                  <span className="model-title">CORN PHENOTYPING (MODEL 3)</span>
                </div>
                <span className={`m3-status-pill ${isM3Unsuitable ? 'warn' : isM3Unavailable ? 'err' : 'ok'}`}>
                  {isM3Unsuitable
                    ? 'Not Suitable for Corn Phenotyping'
                    : isM3Unavailable
                      ? 'Unavailable'
                      : isM3Video
                        ? `Video Tracked (${model3.frames_processed || 0} frames)`
                        : 'Epoch 20 Unified Model'}
                </span>
              </div>

              <div className="model-card-body">
                {isM3Unsuitable || isM3Unavailable ? (
                  <div className="m3-warning-banner">
                    <AlertTriangle size={16} color="#fbbf24" style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{model3.suitability_reason || model3.message || model3.reason || 'Input could not be processed for corn phenotyping.'}</span>
                  </div>
                ) : (
                  <>
                    {model3.suitability_warning && (
                      <div className="m3-warning-banner mb-sm">
                        <Info size={15} color="#fbbf24" style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{model3.suitability_warning}</span>
                      </div>
                    )}

                    {/* Original vs Annotated Visual Panel */}
                    {(m3Original || m3Annotated) && (
                      <div className="m3-visuals-section">
                        <div className={`m3-visuals-grid ${m3Original && m3Annotated && m3Original !== m3Annotated ? 'two-col' : 'one-col'}`}>
                          {m3Original && m3Annotated && m3Original !== m3Annotated && (
                            <div className="m3-img-box">
                              <div className="m3-img-label">Original Input</div>
                              <img src={m3Original} alt="Original corn input" className="m3-preview-img" />
                            </div>
                          )}
                          {m3Annotated && (
                            <div className="m3-img-box">
                              <div className="m3-img-label">
                                {isM3Video ? 'Model 3 Tracked Frame Preview' : 'Model 3 Detections & Segmentation'}
                              </div>
                              <img src={m3Annotated} alt="Model 3 annotated output" className="m3-preview-img" />
                            </div>
                          )}
                        </div>
                        <div className="m3-legend-row">
                          <span className="m3-legend-item"><i style={{ background: '#22c55e' }} /> Ear Box (FCOS)</span>
                          <span className="m3-legend-item"><i style={{ background: '#facc15' }} /> Filled</span>
                          <span className="m3-legend-item"><i style={{ background: '#f97316' }} /> Empty</span>
                          <span className="m3-legend-item"><i style={{ background: '#10b981' }} /> Leaf</span>
                          <span className="m3-legend-item"><i style={{ background: '#06b6d4' }} /> Stem</span>
                          <span className="m3-legend-item"><i style={{ background: '#ec4899' }} /> Silk</span>
                          <span className="m3-legend-item"><i style={{ background: '#8b5cf6' }} /> Husk</span>
                          <span className="m3-legend-item"><i style={{ background: '#3b82f6' }} /> Tassel</span>
                          <span className="m3-legend-item"><i style={{ background: '#ef4444' }} /> Disease Region</span>
                        </div>
                      </div>
                    )}

                    {/* Video Multi-Frame Tracking Summary vs Single Image FCOS Ear Summary */}
                    {isM3Video ? (
                      <div className="m3-video-summary-box">
                        <div className="m3-metric-strip">
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Unique Tracked Ears (Confirmed)</span>
                            <span className="m3-kpi-value">{model3.unique_ear_count ?? 0}</span>
                          </div>
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Frames Analyzed</span>
                            <span className="m3-kpi-value">{model3.frames_processed ?? 0} ({model3.sample_fps ?? 2} fps)</span>
                          </div>
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Occlusions Recovered</span>
                            <span className="m3-kpi-value">{model3.tracking_summary?.re_identified_after_occlusion ?? 0}</span>
                          </div>
                        </div>

                        {Array.isArray(model3.frame_results) && model3.frame_results.length > 0 && (
                          <button
                            className="btn-extracted-frames mt-sm"
                            onClick={() => onOpenFramesModal({ ...model3, is_model3_video: true })}
                          >
                            <Film size={15} />
                            <span>Inspect Model 3 Tracked Frames ({model3.frame_results.length})</span>
                            <ChevronRight size={15} />
                          </button>
                        )}
                      </div>
                    ) : (
                      <div className="m3-tables-wrapper">
                        <div className="m3-metric-strip">
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Ear Count (FCOS Object Detection)</span>
                            <span className="m3-kpi-value">
                              {model3.ear_count ?? 0}
                              {earDets.length > 0 && (
                                <small className="m3-kpi-sub">
                                  {' '}({earDets.map(d => `${(Number(d.confidence || 0) * 100).toFixed(0)}%`).join(', ')})
                                </small>
                              )}
                            </span>
                          </div>
                          <div className="m3-kpi-card">
                            <span className="m3-kpi-label">Cob Surface Seed Ratio</span>
                            <span className="m3-kpi-value">
                              {cobFill.status === 'assessable'
                                ? `~${cobFill.filled_pct}% Filled / ${cobFill.empty_pct}% Empty`
                                : 'Per-ear N/A (not_assessable)'}
                            </span>
                          </div>
                        </div>

                        {partRows.length > 0 && (
                          <div className="m3-table-scroll">
                            <table className="m3-table">
                              <thead>
                                <tr>
                                  <th>Structure / Region</th>
                                  <th>Method</th>
                                  <th>Est. Regions</th>
                                  <th>Coverage</th>
                                  <th>Status / Limitation</th>
                                </tr>
                              </thead>
                              <tbody>
                                {partRows.map((row) => {
                                  const areaPct = ((Number(row.data.area_ratio || 0)) * 100).toFixed(1);
                                  const comps = row.data.component_count ?? 0;
                                  const isWarn = row.key === 'underdeveloped_region' || row.key === 'damaged_region';
                                  return (
                                    <tr key={row.key} className={comps > 0 ? 'row-present' : 'row-absent'}>
                                      <td>
                                        <span className="m3-row-label">
                                          <i style={{ background: row.color }} />
                                          {row.label}
                                        </span>
                                      </td>
                                      <td>Seg. Connected Regions</td>
                                      <td>{comps}</td>
                                      <td>{areaPct}%</td>
                                      <td className={isWarn ? 'text-amber-warn' : ''}>{row.note}</td>
                                    </tr>
                                  );
                                })}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Explicit Model 3 Capability & Reliability Disclosures */}
                    <div className="m3-limits-footer">
                      <span>• Whole-plant detection: <strong>Disabled</strong> (0 annotations)</span>
                      <span>• Per-ear seed fill %: <strong>Not assessable</strong> (no paired ear/seed boxes)</span>
                      <span>• Segmented part counts are connected-component estimates without detector count confidence.</span>
                    </div>
                  </>
                )}
              </div>
            </div>
          );
        })()}

        {/* ========================================================
            SECTION 4: VIDEO FRAMES MODAL TRIGGER (If Video)
            ======================================================== */}
        {videoInference && !['unavailable', 'error'].includes(videoInference.status) && (videoInference.frames_processed > 0) && (
          <div className="video-actions-container">
            <button
              className="btn-extracted-frames"
              onClick={() => onOpenFramesModal(videoInference)}
              id="btn-show-extracted-frames"
            >
              <Film size={15} />
              <span>Show All Extracted Frames ({videoInference.frames_processed})</span>
              <ChevronRight size={15} />
            </button>
          </div>
        )}

        {/* Grounded Agricultural Assistant Guidance & Explanation */}
        {message.text && (() => {
          const rawText = String(typeof message.text === 'string' ? message.text : (message.text?.text || message.text?.message || message.text?.detail || ''));
          // Filter out duplicate treatment and prevention sections if treatmentData is already displayed
          const paragraphs = rawText
            .split('\n\n')
            .filter(p => {
              const clean = p.trim().toLowerCase();

              // Remove redundant natural-language disease summary paragraph across all crops and diseases
              // (e.g. "The identified condition on your Citrus is Greening Disease...",
              //        "The identified condition on your Bell Pepper is Bacterial Spot...",
              //        "The identified condition is...")
              if (
                clean.startsWith('the identified condition on your') ||
                clean.startsWith('the identified condition on') ||
                clean.startsWith('the identified condition is') ||
                clean.startsWith('the diagnosed condition on') ||
                (clean.includes('the identified condition') && (clean.includes('confidence)') || clean.includes('pathogen')))
              ) {
                return false;
              }

              // Filter out duplicate treatment, curability, prevention, and source sections if Treatment Card is rendered
              if (isTreatmentCardRendered) {
                if (
                  clean.startsWith('treatment and management for') ||
                  clean.startsWith('management and care guidance for') ||
                  clean.startsWith('*(note: recommendations can vary') ||
                  clean.startsWith('(note: recommendations can vary') ||
                  clean.startsWith('**1. curable') ||
                  clean.startsWith('1. curable') ||
                  clean.startsWith('**2. treatment') ||
                  clean.startsWith('2. treatment') ||
                  clean.startsWith('**3. precautions') ||
                  clean.startsWith('3. precautions') ||
                  clean.startsWith('**4. prevention') ||
                  clean.startsWith('4. prevention') ||
                  clean.startsWith('**prevention guidelines') ||
                  clean.startsWith('prevention guidelines:') ||
                  clean.startsWith('**recommended management') ||
                  clean.startsWith('*1. cultural') ||
                  clean.startsWith('*2. field sanitation') ||
                  clean.startsWith('*3. moisture') ||
                  clean.startsWith('*4. biological') ||
                  clean.startsWith('*5. sourced chemical') ||
                  clean.startsWith('---') ||
                  clean.startsWith('**authoritative sources:') ||
                  clean.startsWith('authoritative sources:')
                ) {
                  return false;
                }
              }

              // When visual media cards (Model 1 or Model 2) are present, do not reintroduce symptoms or causes as long text paragraphs
              if (hasPlantResult || hasDiseaseModel) {
                if (
                  clean.startsWith('**key diagnostic symptoms') ||
                  clean.startsWith('key diagnostic symptoms:') ||
                  clean.startsWith('**causes & favorable') ||
                  clean.startsWith('causes & favorable') ||
                  clean.startsWith('**distinguishing characteristics') ||
                  clean.startsWith('distinguishing characteristics:') ||
                  clean.startsWith('**spread & transmission') ||
                  clean.startsWith('spread & transmission:') ||
                  clean.startsWith('**overwintering') ||
                  clean.startsWith('overwintering & recurrence:')
                ) {
                  return false;
                }
              }

              return Boolean(clean);
            });

          if (paragraphs.length === 0) return null;

          return (
            <div className="assistant-guidance-container">
              <div className="assistant-text-body">
                {paragraphs.map((paragraph, idx) => (
                  <div key={idx} className="assistant-paragraph-block">
                    {renderFormattedParagraph(paragraph)}
                  </div>
                ))}
              </div>
              {/* Only show bottom sources if treatment panel was not rendered */}
              {(!isTreatmentCardRendered) && (() => {
                const activeSources = (Array.isArray(data.knowledge_sources) && data.knowledge_sources.length > 0)
                  ? data.knowledge_sources
                  : (Array.isArray(data.knowledge?.sources) && data.knowledge.sources.length > 0)
                    ? data.knowledge.sources
                    : (Array.isArray(data.knowledge?.citations) && data.knowledge.citations.length > 0)
                      ? data.knowledge.citations
                      : null;
                if (!activeSources || activeSources.length === 0) return null;
                return (
                  <div className="knowledge-sources-row">
                    <span className="sources-label">Sources:</span>
                    {activeSources.map((src, sIdx) => {
                      if (!src) return null;
                      if (typeof src === 'string') {
                        return (
                          <span key={sIdx} className="source-citation-badge">{src}</span>
                        );
                      }
                      if (typeof src === 'object') {
                        const titleText = src.title || src.name || src.organization || src.source_id || 'Reference Source';
                        const orgText = src.organization && !src.title?.includes(src.organization) ? ` (${src.organization})` : '';
                        const isGeneral = Boolean(src.is_general);
                        const label = isGeneral ? `[General] ${titleText}${orgText}` : `${titleText}${orgText}`;
                        const targetUrl = src.url || src.url_or_doi;
                        if (targetUrl) {
                          return (
                            <a
                              key={sIdx}
                              href={targetUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="source-citation-badge source-citation-link"
                              title={`Open verified article: ${label}`}
                            >
                              <span>{label}</span>
                              <ExternalLink size={10} style={{ opacity: 0.85, flexShrink: 0 }} />
                            </a>
                          );
                        }
                        return (
                          <span key={sIdx} className="source-citation-badge" title={label}>
                            {label}
                          </span>
                        );
                      }
                      return (
                        <span key={sIdx} className="source-citation-badge">
                          {String(src)}
                        </span>
                      );
                    })}
                  </div>
                );
              })()}
            </div>
          );
        })()}

        {/* Footer info & Telemetry Inspector trigger */}
        <div className="assistant-card-footer">
          <button
            className="btn-inspect-telemetry"
            onClick={() => onInspectTelemetry(data)}
            title="Inspect unified debug telemetry"
          >
            <Info size={13} />
            <span>Inspect Debug State</span>
          </button>
          <span className="response-time-tag">
            {typeof message.timestamp === 'string' ? message.timestamp : new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </span>
        </div>
      </div>
    </div>
  );
});

export default MessageItem;
