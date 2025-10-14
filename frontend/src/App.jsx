import React, { useState } from 'react'
import UploadForm from './components/UploadForm'

export default function App() {
  const [result, setResult] = useState(null)

  return (
    <div style={{ padding: 20, fontFamily: 'Arial' }}>
      <h1 style={{ fontSize: 22, fontWeight: 700 }}>Crowd Density — Demo</h1>
      <UploadForm onResult={setResult} />
      {result && (
        <div style={{ marginTop: 20 }}>
          <h3>Result</h3>
          <pre style={{ background: '#f0f0f0', padding: 10 }}>{JSON.stringify(result, null, 2)}</pre>

          {result.result?.heatmap_url && (
            <div style={{ marginTop: 20 }}>
              <h4>Generated Heatmap</h4>
              <img
                src={result.result.heatmap_url}
                alt="Generated Heatmap"
                style={{ maxWidth: '100%', height: 'auto', border: '1px solid #ccc', borderRadius: 6 }}
              />
            </div>
          )}
        </div>
      )}
    </div>
  )
}
