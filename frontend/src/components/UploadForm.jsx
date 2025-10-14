import React, { useState } from 'react'

export default function UploadForm({ onResult }) {
  const [file, setFile] = useState(null)
  const [model, setModel] = useState('cnn')

  const onSubmit = async (e) => {
    e.preventDefault()
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    fd.append('model', model)

    const res = await fetch('/api/process-image', {
      method: 'POST',
      body: fd
    })
    const json = await res.json()
    onResult(json)
  }

  return (
    <form onSubmit={onSubmit} style={{ marginTop: 12 }}>
      <input type="file" accept="image/*" onChange={e => setFile(e.target.files[0])} />
      <div style={{ marginTop: 8 }}>
        <label><input type="radio" value="cnn" checked={model === 'cnn'} onChange={() => setModel('cnn')} /> CNN</label>
        <label style={{ marginLeft: 12 }}><input type="radio" value="self_onn" checked={model === 'self_onn'} onChange={() => setModel('self_onn')} /> Self-ONN</label>
      </div>
      <button type="submit" style={{ marginTop: 8 }}>Process</button>
    </form>
  )
}
