export default function ContextIQLogo({ className = "", iconSize = 32, showName = true }) {
  return <span className={`contextiq-logo ${className}`.trim()}>
    <svg
      className="contextiq-logo-icon"
      width={iconSize}
      height={iconSize}
      viewBox="0 0 64 64"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      focusable="false"
    >
      <rect x="3" y="3" width="58" height="58" rx="16" fill="#CDB77E" />
      <g stroke="#22231E" strokeWidth="3" fill="none" strokeLinejoin="round" strokeLinecap="round">
        <path d="M13 24 L32 13 L51 24 L32 35 Z" />
        <path d="M13 33 L32 44 L51 33" />
        <path d="M13 42 L32 53 L51 42" />
      </g>
      <circle cx="32" cy="24" r="3" fill="#22231E" />
    </svg>
    {showName && <span className="contextiq-wordmark"><span>Context</span><span>IQ</span></span>}
  </span>;
}
