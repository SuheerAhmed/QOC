import type { Option } from "./types";

type Props = {
  sttOptions: Option[];
  llmOptions: Option[];
  stt: string;
  llm: string;
  forceStt: boolean;
  onStt: (id: string) => void;
  onLlm: (id: string) => void;
  onForceStt: (v: boolean) => void;
};

export default function Settings({
  sttOptions,
  llmOptions,
  stt,
  llm,
  forceStt,
  onStt,
  onLlm,
  onForceStt,
}: Props) {
  const sttMeta = sttOptions.find((o) => o.id === stt);
  const llmMeta = llmOptions.find((o) => o.id === llm);

  return (
    <div className="settings-page">
      <section className="card settings-hero">
        <p className="eyebrow">Bank Alfalah · Temporary model lab</p>
        <h2>Pipeline models</h2>
        <p className="muted">
          Choose STT and LLM used for every re-evaluation. This page is for UI finalization and
          will be removed once models are fixed in deployment.
        </p>
      </section>

      <div className="settings-grid">
        <section className="card">
          <div className="card-head">
            <h2>Speech to text</h2>
            <span>Always runs locally</span>
          </div>
          <div className="model-option-list" role="radiogroup" aria-label="STT model">
            {sttOptions.map((o) => (
              <button
                key={o.id}
                type="button"
                role="radio"
                aria-checked={stt === o.id}
                className={stt === o.id ? "model-option active" : "model-option"}
                onClick={() => onStt(o.id)}
              >
                <span className="model-option-radio" aria-hidden />
                <span className="model-option-body">
                  <strong>{o.label}</strong>
                  {o.detail ? <em>{o.detail}</em> : null}
                </span>
              </button>
            ))}
          </div>
          {sttMeta ? (
            <p className="settings-active">
              Active: <strong>{sttMeta.label}</strong>
            </p>
          ) : null}
        </section>

        <section className="card">
          <div className="card-head">
            <h2>Language model</h2>
            <span>Correction + QACE scoring</span>
          </div>
          <div className="model-option-list" role="radiogroup" aria-label="LLM model">
            {llmOptions.map((o) => (
              <button
                key={o.id}
                type="button"
                role="radio"
                aria-checked={llm === o.id}
                className={llm === o.id ? "model-option active" : "model-option"}
                onClick={() => onLlm(o.id)}
              >
                <span className="model-option-radio" aria-hidden />
                <span className="model-option-body">
                  <strong>{o.label}</strong>
                  <em>
                    {o.backend === "ollama"
                      ? "Local · on-box · PII not masked"
                      : o.backend === "openai"
                        ? "Cloud · PII masked before send"
                        : o.backend === "openrouter"
                          ? "Cloud via OpenRouter · PII masked"
                          : o.backend || o.detail || o.id}
                  </em>
                </span>
              </button>
            ))}
          </div>
          {llmMeta ? (
            <p className="settings-active">
              Active: <strong>{llmMeta.label}</strong>
              {llmMeta.backend ? ` · ${llmMeta.backend}` : ""}
            </p>
          ) : null}
        </section>

        <section className="card settings-wide">
          <div className="card-head">
            <h2>Caching</h2>
            <span>Re-runs of the same audio</span>
          </div>
          <label className="settings-toggle">
            <input
              type="checkbox"
              checked={forceStt}
              onChange={(e) => onForceStt(e.target.checked)}
            />
            <span>
              <strong>Force fresh STT / LLM / score</strong>
              <em>Ignore caches and recompute everything for the next run</em>
            </span>
          </label>
        </section>
      </div>
    </div>
  );
}
