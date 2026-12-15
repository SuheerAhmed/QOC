import { useEffect, useRef, useState } from "react";
import { apiFetch } from "./publicPath";

type Person = { name: string; role: string; password?: string };
type Agent = { id: string; name: string; campaign?: string; team?: string };

function RoleHelp() {
  return (
    <span className="role-help">
      <button type="button" className="role-help-btn" aria-label="What each role can do">
        ?
      </button>
      <span className="role-help-pop" role="tooltip">
        <span>
          <strong>Admin</strong> Every call, upload, delete, settings, and this directory.
        </span>
        <span>
          <strong>QA</strong> Uploads and evaluates every call, and can leave notes.
        </span>
        <span>
          <strong>Supervisor</strong> Every call and the dashboard. No upload or settings.
        </span>
        <span>
          <strong>Agent</strong> Only calls tagged with their username. Can leave notes.
        </span>
      </span>
    </span>
  );
}

function roleLabel(role: string) {
  if (role === "qa" || role === "reviewer") return "QA";
  if (role === "admin") return "Admin";
  if (role === "supervisor") return "Supervisor";
  if (role === "agent") return "Agent";
  return role;
}

function PasswordField({
  value,
  onChange,
  placeholder,
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
}) {
  const [shown, setShown] = useState(false);
  return (
    <div className="secret-field">
      <input
        type={shown ? "text" : "password"}
        value={value}
        placeholder={placeholder}
        autoComplete="new-password"
        onChange={(event) => onChange(event.target.value)}
      />
      <button
        type="button"
        className="secret-toggle"
        aria-label={shown ? "Hide password" : "Show password"}
        aria-pressed={shown}
        onClick={() => setShown((current) => !current)}
      >
        {shown ? (
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
            <path d="M3 3l18 18" />
            <path d="M10.6 10.6a2 2 0 0 0 2.8 2.8" />
            <path d="M9.9 5.2A10.8 10.8 0 0 1 12 5c5.5 0 9.5 4.2 11 7-1 1.8-2.6 3.6-4.6 4.9" />
            <path d="M6.1 6.1C4.2 7.4 2.7 9.1 1 12c1.5 2.8 5.5 7 11 7 1.3 0 2.5-.2 3.6-.7" />
          </svg>
        ) : (
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
            <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Z" />
            <circle cx="12" cy="12" r="3" />
          </svg>
        )}
      </button>
    </div>
  );
}

function SavedPassword({ value }: { value: string }) {
  const [shown, setShown] = useState(false);
  return (
    <span className="saved-secret">
      <span className="saved-secret-label">Password</span>
      <span className="saved-secret-value">
        {value ? (shown ? value : "••••••••") : "Set a new password to view it"}
      </span>
      {value ? (
        <button
          type="button"
          className="saved-secret-btn"
          aria-label={shown ? "Hide password" : "Show password"}
          aria-pressed={shown}
          onClick={() => setShown((current) => !current)}
        >
          {shown ? (
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
              <path d="M3 3l18 18" />
              <path d="M10.6 10.6a2 2 0 0 0 2.8 2.8" />
              <path d="M9.9 5.2A10.8 10.8 0 0 1 12 5c5.5 0 9.5 4.2 11 7-1 1.8-2.6 3.6-4.6 4.9" />
              <path d="M6.1 6.1C4.2 7.4 2.7 9.1 1 12c1.5 2.8 5.5 7 11 7 1.3 0 2.5-.2 3.6-.7" />
            </svg>
          ) : (
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
              <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Z" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          )}
        </button>
      ) : null}
    </span>
  );
}

function ChoiceMenu({
  label,
  value,
  options,
  emptyLabel,
  onChange,
}: {
  label: string;
  value: string;
  options: string[];
  emptyLabel: string;
  onChange: (value: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const current = value || emptyLabel;

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: globalThis.MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className={`filter-menu drop-up${open ? " open" : ""}${value ? " active" : ""}`} ref={rootRef}>
      <button
        type="button"
        className="filter-menu-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={label}
        onClick={() => setOpen((currentOpen) => !currentOpen)}
      >
        <span>{current}</span>
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden>
          <path
            d={open ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"}
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </button>
      {open ? (
        <ul className="filter-menu-list" role="listbox" aria-label={label}>
          <li>
            <button
              type="button"
              role="option"
              aria-selected={value === ""}
              className={value === "" ? "active" : undefined}
              onClick={() => {
                onChange("");
                setOpen(false);
              }}
            >
              {emptyLabel}
            </button>
          </li>
          {options.map((name) => (
            <li key={name}>
              <button
                type="button"
                role="option"
                aria-selected={name === value}
                className={name === value ? "active" : undefined}
                onClick={() => {
                  onChange(name);
                  setOpen(false);
                }}
              >
                {name}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function RoleMenu({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const options = [
    { value: "agent", label: "Agent" },
    { value: "qa", label: "QA" },
    { value: "supervisor", label: "Supervisor" },
    { value: "admin", label: "Admin" },
  ];
  const current = options.find((option) => option.value === value)?.label || "QA";

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: globalThis.MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className={`filter-menu drop-up${open ? " open" : ""}`} ref={rootRef}>
      <button
        type="button"
        className="filter-menu-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Role"
        onClick={() => setOpen((currentOpen) => !currentOpen)}
      >
        <span>{current}</span>
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden>
          <path
            d={open ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"}
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </button>
      {open ? (
        <ul className="filter-menu-list" role="listbox" aria-label="Role">
          {options.map((option) => (
            <li key={option.value}>
              <button
                type="button"
                role="option"
                aria-selected={option.value === value}
                className={option.value === value ? "active" : undefined}
                onClick={() => {
                  onChange(option.value);
                  setOpen(false);
                }}
              >
                {option.label}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function NameList({
  label,
  names,
  onChange,
}: {
  label: string;
  names: string[];
  onChange: (names: string[]) => void;
}) {
  const [draft, setDraft] = useState("");
  return (
    <div className="settings-accordion-body">
      <p className="muted">Add or remove a {label.toLowerCase()}. An agent can be on one of each.</p>
      {names.length ? (
        <ul className="people-list">
          {names.map((name) => (
            <li key={name} className="person-row">
              <div className="person-id">
                <strong>{name}</strong>
              </div>
              <div className="person-actions">
                <button type="button" className="btn-secondary" onClick={() => onChange(names.filter((item) => item !== name))}>
                  Remove
                </button>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p className="empty">None yet.</p>
      )}
      <form
        className="agent-add"
        onSubmit={(event) => {
          event.preventDefault();
          const name = draft.trim();
          if (!name || names.some((item) => item.toLowerCase() === name.toLowerCase())) return;
          onChange([...names, name]);
          setDraft("");
        }}
      >
        <label>
          <span>{label} name</span>
          <input value={draft} onChange={(event) => setDraft(event.target.value)} />
        </label>
        <button type="submit" className="run">
          Add {label.toLowerCase()}
        </button>
      </form>
    </div>
  );
}

export default function Directory() {
  const [people, setPeople] = useState<Person[]>([]);
  const [personName, setPersonName] = useState("");
  const [personPassword, setPersonPassword] = useState("");
  const [personRole, setPersonRole] = useState("qa");
  const [accessMsg, setAccessMsg] = useState<string | null>(null);
  const [editingPerson, setEditingPerson] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editRole, setEditRole] = useState("qa");
  const [editPassword, setEditPassword] = useState("");
  const [agents, setAgents] = useState<Agent[]>([]);
  const [campaigns, setCampaigns] = useState<string[]>([]);
  const [teams, setTeams] = useState<string[]>([]);
  const [agentName, setAgentName] = useState("");
  const [agentCampaign, setAgentCampaign] = useState("");
  const [agentTeam, setAgentTeam] = useState("");
  const [agentMsg, setAgentMsg] = useState<string | null>(null);
  const [open, setOpen] = useState<"people" | "agents" | "campaigns" | "teams" | null>(null);

  function applyOrg(data: { agents?: Agent[]; campaigns?: string[]; teams?: string[] }) {
    setAgents(Array.isArray(data.agents) ? data.agents : []);
    setCampaigns(Array.isArray(data.campaigns) ? data.campaigns : []);
    setTeams(Array.isArray(data.teams) ? data.teams : []);
  }

  useEffect(() => {
    apiFetch("/api/access/users")
      .then((res) => res.json())
      .then((data) => setPeople(Array.isArray(data.users) ? data.users : []))
      .catch(() => setPeople([]));
    apiFetch("/api/agents")
      .then((res) => (res.ok ? res.json() : {}))
      .then((data) => applyOrg(data))
      .catch(() => applyOrg({}));
  }, []);

  async function saveAgents(next: Agent[]) {
    const res = await apiFetch("/api/agents", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agents: next }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setAgentMsg("Could not save the agent list");
      return false;
    }
    applyOrg(data);
    return true;
  }

  async function saveNames(kind: "campaigns" | "teams", names: string[]) {
    const res = await apiFetch(kind === "campaigns" ? "/api/campaigns" : "/api/teams", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names }),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok) applyOrg(data);
    else setAgentMsg(`Could not save ${kind}`);
  }

  function section(id: "people" | "agents" | "campaigns" | "teams", title: string, meta: string) {
    return (
      <button
        type="button"
        className="settings-accordion-trigger"
        aria-expanded={open === id}
        onClick={() => setOpen((current) => (current === id ? null : id))}
      >
        <span className="settings-accordion-titles">
          <strong>{title}</strong>
        </span>
        <span className="settings-accordion-meta">
          <span className="settings-accordion-pill">{meta}</span>
          <span className="settings-accordion-toggle" aria-hidden>
            {open === id ? "Hide" : "Show"}
          </span>
        </span>
      </button>
    );
  }

  return (
    <div className="settings-page">
      <p className="muted settings-lead reveal">
        People who can sign in, the agents a call can be tagged to, and the campaign and team on each agent.
      </p>
      <div className="settings-stack">
        <section className={`card settings-accordion${open === "people" ? " open" : ""}`} id="access-panel">
          {section("people", "People", people.length ? `${people.length} people` : "Open")}
          <div className="settings-accordion-panel" aria-hidden={open !== "people"}>
            <div className="settings-accordion-body">
              <div className="access-head">
                <span>Sign-in</span>
                <RoleHelp />
              </div>
              {people.length ? (
                <ul className="people-list">
                  {people.map((person) => (
                    <li key={person.name} className="person-row">
                      <span className="person-mark" aria-hidden>
                        {(person.name || "?").slice(0, 1).toUpperCase()}
                      </span>
                      <div className="person-id">
                        <strong>{person.name}</strong>
                        <span className="person-role">{roleLabel(person.role)}</span>
                        <SavedPassword value={person.password || ""} />
                      </div>
                      <div className="person-actions">
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => {
                            setEditingPerson(person.name);
                            setEditName(person.name);
                            setEditRole(person.role === "reviewer" ? "qa" : person.role);
                            setEditPassword("");
                            setAccessMsg(null);
                          }}
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={async () => {
                            setAccessMsg(null);
                            const res = await apiFetch(`/api/access/users/${encodeURIComponent(person.name)}`, {
                              method: "DELETE",
                            });
                            const data = await res.json().catch(() => ({}));
                            if (!res.ok) {
                              setAccessMsg(data.detail || "Could not remove this person");
                              return;
                            }
                            setPeople(Array.isArray(data.users) ? data.users : []);
                            if (editingPerson === person.name) setEditingPerson(null);
                          }}
                        >
                          Remove
                        </button>
                      </div>
                      {editingPerson === person.name ? (
                        <div className="person-edit">
                          <label>
                            <span>Username</span>
                            <input value={editName} autoComplete="off" onChange={(event) => setEditName(event.target.value)} />
                          </label>
                          <label>
                            <span>Role</span>
                            <RoleMenu value={editRole} onChange={setEditRole} />
                          </label>
                          <label>
                            <span>New password</span>
                            <PasswordField
                              value={editPassword}
                              placeholder="Leave blank to keep the current password"
                              onChange={setEditPassword}
                            />
                          </label>
                          <div className="person-actions">
                            <button
                              type="button"
                              className="run"
                              onClick={async () => {
                                setAccessMsg(null);
                                const res = await apiFetch(`/api/access/users/${encodeURIComponent(person.name)}`, {
                                  method: "PATCH",
                                  headers: { "Content-Type": "application/json" },
                                  body: JSON.stringify({ name: editName.trim(), role: editRole, password: editPassword }),
                                });
                                const data = await res.json().catch(() => ({}));
                                if (!res.ok) {
                                  setAccessMsg(data.detail || "Could not save this person");
                                  return;
                                }
                                setPeople(Array.isArray(data.users) ? data.users : []);
                                setEditingPerson(null);
                                setEditPassword("");
                                setAccessMsg("Saved. That person signs in again if the username, role, or password changed.");
                              }}
                            >
                              Save
                            </button>
                            <button type="button" className="btn-secondary" onClick={() => setEditingPerson(null)}>
                              Cancel
                            </button>
                          </div>
                        </div>
                      ) : null}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="empty">No one else can sign in yet.</p>
              )}
              <form
                className="person-form"
                onSubmit={async (event) => {
                  event.preventDefault();
                  setAccessMsg(null);
                  const res = await apiFetch("/api/access/users", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name: personName, password: personPassword, role: personRole }),
                  });
                  const data = await res.json().catch(() => ({}));
                  if (!res.ok) {
                    setAccessMsg(data.detail || "Could not add this person");
                    return;
                  }
                  setPeople(Array.isArray(data.users) ? data.users : []);
                  setPersonName("");
                  setPersonPassword("");
                  setAccessMsg("Person added.");
                }}
              >
                <label>
                  <span>Username</span>
                  <input value={personName} placeholder="Name" autoComplete="off" onChange={(e) => setPersonName(e.target.value)} />
                </label>
                <label>
                  <span>Password</span>
                  <PasswordField value={personPassword} placeholder="Password" onChange={setPersonPassword} />
                </label>
                <label>
                  <span>Role</span>
                  <RoleMenu value={personRole} onChange={setPersonRole} />
                </label>
                <button type="submit" className="run">
                  Add person
                </button>
              </form>
              {accessMsg ? <p className="settings-ok">{accessMsg}</p> : null}
            </div>
          </div>
        </section>

        <section className={`card settings-accordion${open === "campaigns" ? " open" : ""}`}>
          {section("campaigns", "Campaigns", campaigns.length ? `${campaigns.length}` : "Empty")}
          <div className="settings-accordion-panel" aria-hidden={open !== "campaigns"}>
            <NameList label="Campaign" names={campaigns} onChange={(names) => void saveNames("campaigns", names)} />
          </div>
        </section>

        <section className={`card settings-accordion${open === "teams" ? " open" : ""}`}>
          {section("teams", "Teams", teams.length ? `${teams.length}` : "Empty")}
          <div className="settings-accordion-panel" aria-hidden={open !== "teams"}>
            <NameList label="Team" names={teams} onChange={(names) => void saveNames("teams", names)} />
          </div>
        </section>

        <section className={`card settings-accordion${open === "agents" ? " open" : ""}`}>
          {section("agents", "Agents", agents.length ? `${agents.length} listed` : "Empty")}
          <div className="settings-accordion-panel" aria-hidden={open !== "agents"}>
            <div className="settings-accordion-body">
              <p className="muted">
                These names appear when a call is uploaded. The campaign and team chosen here are used on the
                dashboard. To let someone sign in and see only their own calls, add the same name under People
                with the role Agent.
              </p>
              {agents.length ? (
                <ul className="people-list">
                  {agents.map((agent) => (
                    <li key={agent.id} className="person-row agent-assign">
                      <div className="person-id">
                        <strong>{agent.name}</strong>
                        <span className="person-role">
                          {[agent.campaign, agent.team].filter(Boolean).join(" · ") || "No campaign or team"}
                        </span>
                      </div>
                      <div className="agent-assign-fields">
                      <label>
                        <span>Campaign</span>
                        <ChoiceMenu
                          label="Campaign"
                          value={agent.campaign || ""}
                          options={campaigns}
                          emptyLabel="None"
                          onChange={(campaign) =>
                            void saveAgents(
                              agents.map((item) => (item.id === agent.id ? { ...item, campaign } : item))
                            )
                          }
                        />
                      </label>
                      <label>
                        <span>Team</span>
                        <ChoiceMenu
                          label="Team"
                          value={agent.team || ""}
                          options={teams}
                          emptyLabel="None"
                          onChange={(team) =>
                            void saveAgents(agents.map((item) => (item.id === agent.id ? { ...item, team } : item)))
                          }
                        />
                      </label>
                      <div className="person-actions">
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => void saveAgents(agents.filter((item) => item.id !== agent.id))}
                        >
                          Remove
                        </button>
                      </div>
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="empty">No agents yet.</p>
              )}
              <form
                className="agent-add"
                onSubmit={(event) => {
                  event.preventDefault();
                  const name = agentName.trim();
                  if (!name) return;
                  setAgentMsg(null);
                  void saveAgents([
                    ...agents,
                    { id: name, name, campaign: agentCampaign, team: agentTeam },
                  ]).then((ok) => {
                    if (!ok) return;
                    setAgentName("");
                    setAgentCampaign("");
                    setAgentTeam("");
                    setAgentMsg("Added. Choose this name in the Agent field on Evaluate.");
                  });
                }}
              >
                <label>
                  <span>Agent name</span>
                  <input
                    value={agentName}
                    placeholder="Name used on the call"
                    onChange={(e) => setAgentName(e.target.value)}
                  />
                </label>
                <label>
                  <span>Campaign</span>
                  <ChoiceMenu
                    label="Campaign"
                    value={agentCampaign}
                    options={campaigns}
                    emptyLabel="None"
                    onChange={setAgentCampaign}
                  />
                </label>
                <label>
                  <span>Team</span>
                  <ChoiceMenu
                    label="Team"
                    value={agentTeam}
                    options={teams}
                    emptyLabel="None"
                    onChange={setAgentTeam}
                  />
                </label>
                <button type="submit" className="run">
                  Add agent
                </button>
              </form>
              {agentMsg ? <p className="settings-ok">{agentMsg}</p> : null}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
