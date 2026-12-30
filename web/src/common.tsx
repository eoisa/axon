import { useEffect, useRef, useState, type ReactNode, type ButtonHTMLAttributes } from 'react'
import { Check, ChevronDown, Copy, LoaderCircle, X } from 'lucide-react'
import { active, type Job } from './data'

export function IconButton({
  title,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { title: string }) {
  return (
    <button type="button" className="icon-btn" title={title} aria-label={title} {...rest}>
      {children}
    </button>
  )
}
export function Modal({
  title,
  close,
  children,
  wide = false,
}: {
  title: string
  close: () => void
  children: ReactNode
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current!
    d.showModal()
    return () => d.close()
  }, [])
  return (
    <dialog
      aria-label={title}
      className={wide ? 'modal wide' : 'modal'}
      ref={ref}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) {
          const r = ref.current!.getBoundingClientRect()
          if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) close()
        }
      }}
    >
      <header>
        <h2>{title}</h2>
        <IconButton title="Close" onClick={close}>
          <X size={19} />
        </IconButton>
      </header>
      {children}
    </dialog>
  )
}
export function Drop({
  trigger,
  label,
  children,
  className = '',
  disabled = false,
}: {
  trigger: ReactNode
  label: string
  children: (close: () => void) => ReactNode
  className?: string
  disabled?: boolean
}) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    function click(e: Event) {
      if (!ref.current?.contains(e.target as Node)) setOpen(false)
    }
    function key(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        setOpen(false)
        ref.current?.querySelector('button')?.focus()
      }
    }
    document.addEventListener('pointerdown', click)
    document.addEventListener('focusin', click)
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('pointerdown', click)
      document.removeEventListener('focusin', click)
      document.removeEventListener('keydown', key)
    }
  }, [open])
  return (
    <div ref={ref} className={'drop ' + className + (open ? ' open' : '')}>
      <button
        className="trigger"
        disabled={disabled}
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-label={className === 'model-select' ? undefined : label}
        title={label}
      >
        {trigger}
        <ChevronDown size={16} />
      </button>
      {open && <div className="menu">{children(() => setOpen(false))}</div>}
    </div>
  )
}
export function CopyBox({ text }: { text: string }) {
  const [done, setDone] = useState(false)
  const [error, setError] = useState(false)
  return (
    <div className="code">
      <pre>{text}</pre>
      <IconButton
        title={done ? 'Copied' : 'Copy'}
        onClick={() =>
          navigator.clipboard
            .writeText(text)
            .then(() => {
              setDone(true)
              setTimeout(() => setDone(false), 1800)
            })
            .catch(() => setError(true))
        }
      >
        {done ? <Check size={16} /> : <Copy size={16} />}
      </IconButton>
      {error && <small>Select and copy the text manually.</small>}
    </div>
  )
}
export function ModelIcon({ arch }: { arch?: string }) {
  const qwen = arch?.startsWith('qwen')
  return (
    <span className={'model-icon ' + (qwen ? 'qwen' : '')}>
      <svg
        viewBox="0 0 32 32"
        width="27"
        height="27"
        fill="none"
        stroke="currentColor"
        strokeLinejoin="round"
        strokeWidth="2.1"
      >
        {qwen ? (
          [0, 120, 240].map((angle) => (
            <path key={angle} transform={'rotate(' + angle + ' 16 16)'} d="M16 2.7 24.7 18H15.9L11.6 10.3Z" />
          ))
        ) : (
          <>
            <path d="M16 3 30 10 16 17 2 10Z" />
            <path d="m2 16 14 7 14-7M2 22l14 7 14-7" />
          </>
        )}
      </svg>
    </span>
  )
}
export function Status({ job }: { job: Job }) {
  return (
    <span className={'status ' + job.status}>
      {active(job) ? (
        <LoaderCircle className="spin" size={13} />
      ) : job.status === 'completed' ? (
        <Check size={13} strokeWidth={2.8} />
      ) : (
        <i />
      )}
      {job.status}
    </span>
  )
}
export function Tabs<T extends string>({
  items,
  current,
  onChange,
}: {
  items: readonly T[]
  current: T
  onChange: (name: T) => void
}) {
  return (
    <div className="tabs">
      {items.map((name) => (
        <button type="button" key={name} onClick={() => onChange(name)} aria-pressed={name === current}>
          {name}
        </button>
      ))}
    </div>
  )
}
export function Loading() {
  return (
    <div className="empty">
      <LoaderCircle className="spin" size={22} /> Loading…
    </div>
  )
}
