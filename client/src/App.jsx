import { useState } from "react"
import axios from "axios"
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts"

const API = "http://127.0.0.1:8000"

const CLASS_COLORS = {
  melanoma: "#e74c3c",
  basal_cell_carcinoma: "#e67e22",
  squamous_cell_carcinoma: "#f39c12",
  actinic_keratosis: "#f1c40f",
  benign_keratosis: "#2ecc71",
  nevus: "#27ae60",
  dermatofibroma: "#3498db",
  vascular: "#9b59b6",
}

export default function App() {
  const [image, setImage]       = useState(null)
  const [preview, setPreview]   = useState(null)
  const [result, setResult]     = useState(null)
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState(null)

  const [meta, setMeta] = useState({
    age: 45,
    sex: "male",
    site: "back",
    fitzpatrick: 0,
    diameter: 0,
  })

  const handleImage = (e) => {
    const file = e.target.files[0]
    if (!file) return
    setImage(file)
    setPreview(URL.createObjectURL(file))
    setResult(null)
    setError(null)
  }

  const handlePredict = async () => {
    if (!image) return
    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append("file", image)
      form.append("age", meta.age)
      form.append("sex", meta.sex)
      form.append("site", meta.site)
      form.append("fitzpatrick", meta.fitzpatrick)
      form.append("diameter", meta.diameter)

      const res = await axios.post(`${API}/predict`, form)
      setResult(res.data)
    } catch (err) {
      setError("Prediction failed. Make sure the API is running.")
    }
    setLoading(false)
  }

  const chartData = result
    ? Object.entries(result.probabilities)
        .map(([cls, prob]) => ({ cls: cls.replace(/_/g, " "), prob, raw: cls }))
        .sort((a, b) => b.prob - a.prob)
    : []

  return (
    <div style={{ minHeight: "100vh", background: "#0f1117", color: "#e0e0e0", fontFamily: "system-ui, sans-serif" }}>
      
      {/* Header */}
      <div style={{ background: "#1a1d2e", borderBottom: "1px solid #2a2d3e", padding: "16px 32px" }}>
        <h1 style={{ margin: 0, fontSize: 22, color: "#fff" }}>🔬 Skin Disease Detection</h1>
        <p style={{ margin: "4px 0 0", fontSize: 13, color: "#888" }}>
          DINOv2 + Dual Encoder · AUROC 0.9389
        </p>
      </div>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "32px 24px", display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
        
        {/* Left Panel — Input */}
        <div>
          {/* Image Upload */}
          <div style={{ background: "#1a1d2e", borderRadius: 12, padding: 24, marginBottom: 20 }}>
            <h2 style={{ margin: "0 0 16px", fontSize: 16, color: "#fff" }}>Upload Image</h2>
            
            <label style={{
              display: "block", border: "2px dashed #2a2d3e", borderRadius: 10,
              padding: 24, textAlign: "center", cursor: "pointer",
              background: preview ? "#0f1117" : "#12151f"
            }}>
              <input type="file" accept="image/*" onChange={handleImage} style={{ display: "none" }} />
              {preview
                ? <img src={preview} alt="preview" style={{ maxHeight: 220, borderRadius: 8, maxWidth: "100%" }} />
                : <div style={{ color: "#555" }}>
                    <div style={{ fontSize: 40 }}>📁</div>
                    <div style={{ marginTop: 8 }}>Click to upload skin lesion image</div>
                  </div>
              }
            </label>
          </div>

          {/* Metadata Form */}
          <div style={{ background: "#1a1d2e", borderRadius: 12, padding: 24, marginBottom: 20 }}>
            <h2 style={{ margin: "0 0 16px", fontSize: 16, color: "#fff" }}>Patient Metadata</h2>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              {[
                { label: "Age", key: "age", type: "number" },
                { label: "Diameter (mm)", key: "diameter", type: "number" },
                { label: "Fitzpatrick", key: "fitzpatrick", type: "number" },
              ].map(({ label, key, type }) => (
                <div key={key}>
                  <label style={{ fontSize: 12, color: "#888", display: "block", marginBottom: 4 }}>{label}</label>
                  <input
                    type={type}
                    value={meta[key]}
                    onChange={e => setMeta({ ...meta, [key]: parseFloat(e.target.value) })}
                    style={{ width: "100%", background: "#0f1117", border: "1px solid #2a2d3e", borderRadius: 6, padding: "8px 10px", color: "#fff", fontSize: 14, boxSizing: "border-box" }}
                  />
                </div>
              ))}

              <div>
                <label style={{ fontSize: 12, color: "#888", display: "block", marginBottom: 4 }}>Sex</label>
                <select value={meta.sex} onChange={e => setMeta({ ...meta, sex: e.target.value })}
                  style={{ width: "100%", background: "#0f1117", border: "1px solid #2a2d3e", borderRadius: 6, padding: "8px 10px", color: "#fff", fontSize: 14 }}>
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
              </div>

              <div style={{ gridColumn: "1 / -1" }}>
                <label style={{ fontSize: 12, color: "#888", display: "block", marginBottom: 4 }}>Anatomical Site</label>
                <select value={meta.site} onChange={e => setMeta({ ...meta, site: e.target.value })}
                  style={{ width: "100%", background: "#0f1117", border: "1px solid #2a2d3e", borderRadius: 6, padding: "8px 10px", color: "#fff", fontSize: 14 }}>
                  {["back","face","scalp","neck","chest","abdomen","lower extremity","upper extremity","hand","foot","genital","ear"].map(s => (
                    <option key={s} value={s}>{s}</option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Predict Button */}
          <button onClick={handlePredict} disabled={!image || loading}
            style={{
              width: "100%", padding: "14px", borderRadius: 10, border: "none",
              background: loading ? "#2a2d3e" : "#4f46e5", color: "#fff",
              fontSize: 16, fontWeight: 600, cursor: image ? "pointer" : "not-allowed"
            }}>
            {loading ? "Analyzing..." : "Analyze Lesion"}
          </button>

          {error && <p style={{ color: "#e74c3c", marginTop: 12, fontSize: 13 }}>{error}</p>}
        </div>

        {/* Right Panel — Results */}
        <div>
          {!result && (
            <div style={{ background: "#1a1d2e", borderRadius: 12, padding: 40, textAlign: "center", color: "#555" }}>
              <div style={{ fontSize: 48 }}>🧬</div>
              <p style={{ marginTop: 12 }}>Upload an image and click Analyze to see results</p>
            </div>
          )}

          {result && (
            <>
              {/* Prediction Card */}
              <div style={{
                background: "#1a1d2e", borderRadius: 12, padding: 24, marginBottom: 20,
                borderLeft: `4px solid ${CLASS_COLORS[result.prediction] || "#4f46e5"}`
              }}>
                <p style={{ margin: "0 0 4px", fontSize: 12, color: "#888" }}>Prediction</p>
                <h2 style={{ margin: "0 0 8px", fontSize: 24, color: CLASS_COLORS[result.prediction] || "#fff" }}>
                  {result.prediction.replace(/_/g, " ").toUpperCase()}
                </h2>
                <p style={{ margin: 0, fontSize: 14, color: "#888" }}>
                  Confidence: <span style={{ color: "#fff", fontWeight: 600 }}>{(result.confidence * 100).toFixed(1)}%</span>
                </p>
              </div>

              {/* Heatmap */}
              <div style={{ background: "#1a1d2e", borderRadius: 12, padding: 24, marginBottom: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 14, color: "#888" }}>Attention Heatmap</h3>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                  <div>
                    <p style={{ margin: "0 0 6px", fontSize: 11, color: "#555" }}>Original</p>
                    <img src={preview} style={{ width: "100%", borderRadius: 8 }} />
                  </div>
                  <div>
                    <p style={{ margin: "0 0 6px", fontSize: 11, color: "#555" }}>Model Focus</p>
                    <img src={`data:image/jpeg;base64,${result.heatmap_base64}`} style={{ width: "100%", borderRadius: 8 }} />
                  </div>
                </div>
              </div>

              {/* Probability Chart */}
              <div style={{ background: "#1a1d2e", borderRadius: 12, padding: 24 }}>
                <h3 style={{ margin: "0 0 16px", fontSize: 14, color: "#888" }}>Class Probabilities</h3>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={chartData} layout="vertical" margin={{ left: 20 }}>
                    <XAxis type="number" domain={[0, 1]} tick={{ fill: "#555", fontSize: 11 }} />
                    <YAxis type="category" dataKey="cls" tick={{ fill: "#aaa", fontSize: 11 }} width={140} />
                    <Tooltip
                      formatter={(v) => `${(v * 100).toFixed(1)}%`}
                      contentStyle={{ background: "#1a1d2e", border: "1px solid #2a2d3e", borderRadius: 8 }}
                    />
                    <Bar dataKey="prob" radius={[0, 4, 4, 0]}>
                      {chartData.map((entry) => (
                        <Cell key={entry.raw} fill={CLASS_COLORS[entry.raw] || "#4f46e5"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
