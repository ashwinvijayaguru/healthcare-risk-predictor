import { useCallback, useEffect, useMemo, useState } from "react";
import IntakeForm from "./components/IntakeForm";
import RiskBand from "./components/RiskBand";
import DotMatrix from "./components/DotMatrix";
import Attribution from "./components/Attribution";
import RedFlags from "./components/RedFlags";
import PatientLetter from "./components/PatientLetter";
import {
  DEFAULT_INTAKE,
  DEFAULT_PUBLIC_INTAKE,
  PRESETS,
  PUBLIC_PRESETS,
  getFormSchema,
  getModelInfo,
  scorePatient,
} from "./lib/api";
import type { Assessment, FormSchema, Intake, ModelInfo, Profile } from "./lib/types";

/** A deployed visitor must never be told to run a terminal command. */
const isLocalDev =
  typeof window !== "undefined" &&
  ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);

export default function App() {
  const [profile, setProfile] = useState<Profile>("public_clinical");
  const [schema, setSchema] = useState<FormSchema | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [intake, setIntake] = useState<Intake>({ ...DEFAULT_PUBLIC_INTAKE });
  const [preset, setPreset] = useState<string | null>(null);
  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [scoring, setScoring] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([getFormSchema(profile), getModelInfo(profile)])
      .then(([s, m]) => {
        setSchema(s);
        setModel(m);
        setBootError(null);
      })
      .catch((e: Error) => setBootError(e.message));
  }, [profile]);

  // Switching model switches the whole input contract, so the form is reset
  // rather than carrying values the new model has no slot for.
  const switchProfile = (next: Profile) => {
    if (next === profile) return;
    setProfile(next);
    setIntake({ ...(next === "full" ? DEFAULT_INTAKE : DEFAULT_PUBLIC_INTAKE) });
    setPreset(null);
    setAssessment(null);
    setError(null);
  };

  const presets = profile === "full" ? PRESETS : PUBLIC_PRESETS;

  const update = useCallback((name: string, value: number) => {
    setIntake((current) => ({ ...current, [name]: value }));
    setPreset(null);
  }, []);

  const applyPreset = (id: string) => {
    const found = presets.find((p) => p.id === id);
    if (!found) return;
    setIntake({ ...found.intake });
    setPreset(id);
    setAssessment(null);
    setError(null);
  };

  const reset = () => {
    setIntake({ ...(profile === "full" ? DEFAULT_INTAKE : DEFAULT_PUBLIC_INTAKE) });
    setPreset(null);
    setAssessment(null);
    setError(null);
  };

  const run = async () => {
    setScoring(true);
    setError(null);
    try {
      const ref = `DEMO-${Date.now().toString(36).toUpperCase()}`;
      setAssessment(await scorePatient(ref, intake, profile));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setScoring(false);
    }
  };

  const trained = useMemo(
    () => (model ? new Date(model.trained_at).toLocaleDateString() : null),
    [model],
  );

  return (
    <div className="shell">
      {/* The deployed demo is public and ungated, so what this is has to be the
          first thing a stranger reads — above all, that the form is not a place
          to type real patient information. */}
      <div className="demo-bar" role="note">
        <strong>Demonstration only.</strong> Trained on public research and synthetic data,
        not clinically validated, and not for use in care decisions.{" "}
        <span>Do not enter real patient information.</span>
      </div>

      <header className="masthead">
        <div>
          <h1>Care Risk Console</h1>
          <p>
            Find members likely to need urgent hospital care in the next 6–12 months, and
            explain why in language they can read.
          </p>
        </div>
        <div className="masthead-meta">
          <span>
            <span className="status-dot" data-state={bootError ? "down" : "up"} />
            {bootError ? "API unreachable" : "Connected"}
          </span>
          {model && (
            <span>
              v{model.model_version} · trained {trained}
            </span>
          )}
        </div>
      </header>

      {model && (
        <div className={`modelbar${model.has_sdoh ? "" : " modelbar--limited"}`}>
          <div className="modelbar__choice" role="radiogroup" aria-label="Model">
            {model.available_profiles.map((p) => (
              <button
                key={p}
                role="radio"
                aria-checked={profile === p}
                onClick={() => switchProfile(p)}
              >
                {p === "full" ? "Synthetic cohort" : "Real public data"}
              </button>
            ))}
          </div>
          <p>
            <strong>{model.profile_label}.</strong> {model.profile_source}.{" "}
            {model.profile_caveat}
          </p>
        </div>
      )}

      <div className="workspace">
        <div className="column">
          <div className="panel">
            <div className="panel__head">
              <h2>Start from an example</h2>
            </div>
            <div className="panel__body">
              <div className="presets">
                {presets.map((p) => (
                  <button
                    key={p.id}
                    className="preset"
                    aria-pressed={preset === p.id}
                    onClick={() => applyPreset(p.id)}
                  >
                    <strong>{p.name}</strong>
                    <span>{p.note}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {schema && (
            <IntakeForm groups={schema.groups} values={intake} onChange={update} />
          )}

          <div className="actions">
            <button className="button" onClick={run} disabled={scoring || !schema}>
              {scoring ? "Scoring…" : "Score this member"}
            </button>
            <button className="button button--quiet" onClick={reset}>
              Clear the form
            </button>
          </div>
        </div>

        <div className="column column--results">
          {bootError && (
            <div className="notice">
              <strong>The scoring service is not responding.</strong>
              {isLocalDev ? (
                <>
                  {bootError}. Start it with <code>uvicorn api.main:app --reload</code> and
                  reload this page.
                </>
              ) : (
                <>
                  Nothing you did caused this. The service may be starting up — wait a few
                  seconds and reload.
                </>
              )}
            </div>
          )}

          {error && !bootError && (
            <div className="notice">
              <strong>That record could not be scored.</strong>
              {error}
            </div>
          )}

          {!assessment && !bootError && (
            <div className="empty">
              <h2>No member scored yet</h2>
              <p>
                Pick an example or fill in the record on the left, then score it. You will get a
                risk band, the factors behind it, any clinical red flags, and a summary written
                for the patient.
              </p>
              {schema && <p>{schema.outcome_definition}</p>}
            </div>
          )}

          {assessment && (
            <>
              <div className="panel">
                <div className="panel__head">
                  <h2>Risk of becoming a high utilizer</h2>
                  <span>scored in {assessment.latency_ms} ms</span>
                </div>
                <div className="panel__body">
                  <RiskBand assessment={assessment} model={model} />
                  <DotMatrix filled={assessment.expected_in_100} />
                </div>
              </div>

              <div className="panel">
                <div className="panel__head">
                  <h2>Summary for the care team</h2>
                </div>
                <div className="panel__body">
                  <p className="summary-text">{assessment.clinician_summary}</p>
                </div>
              </div>

              <Attribution assessment={assessment} />
              <RedFlags
                flags={assessment.red_flags}
                notAssessed={assessment.rules_not_assessed}
                hasSdoh={assessment.has_sdoh}
              />

              <div className="panel">
                <div className="panel__head">
                  <h2>Summary for the patient</h2>
                  <span>
                    {assessment.patient_summary.source === "llm"
                      ? "language model"
                      : "template"}
                  </span>
                </div>
                <div className="panel__body">
                  <PatientLetter summary={assessment.patient_summary} />
                </div>
              </div>

              <p className="disclaimer">{assessment.disclaimer}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
