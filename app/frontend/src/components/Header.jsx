import React from 'react';
import { Sprout, Terminal, RotateCcw, Cpu, Sparkles } from 'lucide-react';

export default function Header({ 
  onToggleDebug, 
  isDebugOpen, 
  onResetChat, 
  backendStatus 
}) {
  return (
    <header className="app-header">
      <div className="header-left">
        <div className="brand-logo">
          <Sprout size={22} color="var(--primary-emerald)" strokeWidth={2.5} />
        </div>
        <div className="brand-titles">
          <h1>ALEXA FARMS</h1>
          <div className="brand-subtitle">
            <span className="live-dot" />
            AI Plant Assistant
          </div>
        </div>
      </div>

      <div className="header-actions">
        {/* Device & Model Status Pill */}
        <div 
          className="status-pill" 
          title={`Backend: ${backendStatus?.service || 'Alexa Farms API'} | Device: ${backendStatus?.device || 'CPU'} | Model 1: ${backendStatus?.models?.model1?.available ? 'Available' : 'Missing'} | Model 2 V4: ${backendStatus?.models?.model2?.available ? 'Available' : 'Missing'} | Model 3: ${backendStatus?.models?.model3?.available ? 'Available' : 'Missing'} | Model 3.1: ${backendStatus?.models?.model3_1?.available ? 'Available' : 'Missing'}`}
        >
          <Cpu size={14} color="var(--primary-emerald)" />
          <span>
            {!backendStatus 
              ? 'Connecting...' 
              : backendStatus.models?.model1?.available 
                ? `M1/M2/M3/M3.1 Ready (${backendStatus.device?.includes('CUDA') ? 'GPU' : 'CPU'})` 
                : 'Models Unavailable'}
          </span>
        </div>

        {/* Developer Debug Toggle Button */}
        <button 
          id="btn-toggle-debug"
          className={`btn-icon ${isDebugOpen ? 'active' : ''}`}
          onClick={onToggleDebug}
          title="Toggle Developer & Input Debug Panel"
        >
          <Terminal size={17} />
          <span className="btn-icon-label">Debug Panel</span>
        </button>

        {/* Reset Conversation */}
        <button 
          id="btn-reset-chat"
          className="btn-icon"
          onClick={onResetChat}
          title="Clear Conversation"
        >
          <RotateCcw size={16} />
        </button>
      </div>
    </header>
  );
}
