import { useEffect, useRef, useState } from 'react'

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const MAX_SIZE = 4 * 1024 * 1024
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp']

function App() {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)

  useEffect(() => {
    if (!file) return setPreview('')
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const selectFile = (selected) => {
    setError('')
    setResult(null)
    if (!selected) return
    if (!ACCEPTED_TYPES.includes(selected.type)) {
      return setError('Please choose a JPEG, PNG, or WebP image.')
    }
    if (selected.size > MAX_SIZE) {
      return setError('Please choose an image smaller than 10 MB.')
    }
    setFile(selected)
  }

  const analyze = async () => {
    if (!file || loading) return
    setLoading(true)
    setError('')
    const formData = new FormData()
    formData.append('file', file)
    try {
      const response = await fetch(`${API_URL}/api/predict`, { method: 'POST', body: formData })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Prediction failed.')
      setResult(data)
    } catch (err) {
      setError(err.message === 'Failed to fetch'
        ? 'Cannot reach the prediction server. Make sure the FastAPI backend is running.'
        : err.message)
    } finally {
      setLoading(false)
    }
  }

  const reset = () => {
    setFile(null)
    setResult(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  return (
    <main className="page-shell">
      <nav><div className="brand"><span className="brand-mark">M</span><span>MangoScan</span></div><span className="model-pill">BEiT AI model</span></nav>
      <section className="hero">
        <div className="eyebrow">Leaf health intelligence</div>
        <h1>Spot mango leaf disease<br /><em>before it spreads.</em></h1>
        <p>Upload a clear photo of a mango leaf. Our AI will identify the most likely condition and show its confidence in seconds.</p>
      </section>

      <section className="workspace">
        <div className="upload-panel">
          <div
            className={`drop-zone ${dragging ? 'dragging' : ''} ${preview ? 'has-image' : ''}`}
            onClick={() => !preview && inputRef.current?.click()}
            onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => { event.preventDefault(); setDragging(false); selectFile(event.dataTransfer.files[0]) }}
          >
            {preview ? (
              <><img src={preview} alt="Selected mango leaf" /><button className="change-button" onClick={(event) => { event.stopPropagation(); inputRef.current?.click() }}>Change image</button></>
            ) : (
              <div className="upload-copy"><div className="leaf-icon">⌁</div><h2>Drop your leaf photo here</h2><p>or click to browse your device</p><span>JPG, PNG or WebP · max 4 MB</span></div>
            )}
            <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={(event) => selectFile(event.target.files[0])} />
          </div>
          {error && <div className="error" role="alert">{error}</div>}
          <button className="analyze-button" disabled={!file || loading} onClick={analyze}>{loading ? <><span className="spinner" /> Analyzing leaf…</> : 'Analyze leaf'}</button>
          {file && <button className="reset-button" onClick={reset}>Start over</button>}
        </div>

        <aside className={`result-panel ${result ? 'visible' : ''}`}>
          {!result ? (
            <div className="empty-result"><div className="scan-icon">◎</div><h2>Your result will appear here</h2><p>Select a leaf image, then run the analysis.</p></div>
          ) : (
            <div className="result-content">
              <span className="result-label">Top match</span>
              <h2>{result.class_name}</h2>
              <div className="confidence-row"><span>Model confidence</span><strong>{Math.round(result.confidence * 100)}%</strong></div>
              <div className="confidence-track"><span style={{ width: `${result.confidence * 100}%` }} /></div>
              <h3>Top predictions</h3>
              <div className="rankings">{result.top_predictions.map((item) => (
                <div className="ranking" key={item.class_name}><span>{item.class_name}</span><div className="mini-track"><i style={{ width: `${item.confidence * 100}%` }} /></div><strong>{(item.confidence * 100).toFixed(1)}%</strong></div>
              ))}</div>
              <p className="disclaimer">AI predictions are a screening aid. Consult a local agricultural specialist before treating your trees.</p>
            </div>
          )}
        </aside>
      </section>
      <footer>Built for healthier mango orchards <span>•</span> 8-class disease classifier</footer>
    </main>
  )
}

export default App
