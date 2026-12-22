import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { StrictMode } from "react";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "../../api/client";
import type { CloneDraftOut, DesignOut, VoiceAssignment } from "../../api/types";
import { NARRATOR_ROW } from "../../api/types";
import { makeBook, makeDesign, makeJob, makeTake, makeVoice } from "../../test/fixtures";
import { errorResponse, jsonResponse, type MockApi, mockApi, renderWithProviders, waitOutDoubleClick } from "../../test/utils";
import { clipNeedsWords, plainCloneNote } from "./newVoice";
import { NewVoiceDialog } from "./NewVoiceDialog";

const ID = "0123456789ab";
const DESIGN = `/api/designs/${ID}`;
const DRAFTS = "/api/voices/clone/drafts";
const DRAFT = `${DRAFTS}/aaaaaaaaaaaa`;
const ALICE = { book_id: "b1", character_id: "alice", name: "Alice" };
const forAlice = { bookId: "b1", characterId: "alice", name: "Alice" };

const designJob = (over = {}) =>
  makeJob({ job_id: "job-d", book_id: `design:${ID}`, kind: "design", progress_text: "designing take 1 of 3", ...over });

const castWith = (voiceId: string, over: Partial<VoiceAssignment> = {}): VoiceAssignment => ({
  schema_version: 1,
  book_id: "b1",
  stage: "draft",
  narrator_voice_id: "v-narr",
  assignments: { alice: voiceId },
  thought_voice_id: null,
  created_at: "2026-12-21T10:00:00Z",
  ...over,
});

const draft = (over: Partial<CloneDraftOut> = {}): CloneDraftOut => ({
  draft_id: "aaaaaaaaaaaa",
  name: "Alice",
  engine: "breeze",
  transcript: "Call me Alice.",
  clone_note: "cloned from the clip and its transcript",
  sample_url: null,
  ...over,
});

const count = (server: MockApi, method: string, url: string) =>
  server.calls.filter((c) => c.method === method && c.url === url).length;

/** The requests every window makes, plus the ones that end a happy path. */
function serve(): MockApi {
  return mockApi()
    .get("/api/books", { books: [makeBook({ book_id: "b1", title: "Night Train" })] })
    .get("/api/voices", { voices: [], unreadable: [] })
    .post(`${DESIGN}/keep`, makeVoice({ voice_id: "v-new", name: "Old janitor" }), 201)
    .post(DRAFTS, draft(), 201)
    .post(`${DRAFT}/sample`, {
      voice_id: "aaaaaaaaaaaa",
      duration_seconds: 3,
      cost_usd: 0,
      audition_url: `${DRAFT}/sample.wav`,
    })
    .post(`${DRAFT}/save`, { ...makeVoice({ voice_id: "v-new", name: "Alice" }), clone_note: null }, 201)
    .delete(DRAFT, null, 204)
    .post("/api/books/b1/assignment/cast", castWith("v-new"));
}

type User = ReturnType<typeof userEvent.setup>;
const click = async (user: User, name: string | RegExp) => user.click(await screen.findByRole("button", { name }));

/** A footer button of a step that has only just appeared. */
const clickNext = async (user: User, name: string) => {
  await screen.findByRole("button", { name });
  await waitOutDoubleClick();
  await click(user, name);
};

/** A take of a design that has only just appeared, once it can be pressed. */
const takeRow = async (n: number) => {
  await screen.findByRole("listitem", { name: `take ${n}` });
  await waitOutDoubleClick();
  return screen.getByRole("listitem", { name: `take ${n}` });
};

async function fillClone(user: User) {
  await user.click(screen.getByRole("tab", { name: "Clone" }));
  await user.upload(screen.getByLabelText("audio file"), new File(["wav"], "alice.wav", { type: "audio/wav" }));
  await user.click(screen.getByRole("checkbox", { name: /permission to clone/ }));
  await user.type(screen.getByLabelText("your name"), "Tester");
}

describe("New voice window: describe", () => {
  it("describe, listen, keep, and the character has it", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onCast = vi.fn();
    let made: DesignOut = makeDesign({ name: "Alice", for_character: ALICE, takes: [], recommended: null, live_job_id: "job-d", incomplete: true });
    let running = true;
    const server = serve()
      .on("POST", "/api/designs", () => jsonResponse({ design: made, job: designJob() }, 202))
      .on("GET", "/api/jobs/job-d", () => designJob(running ? {} : { state: "succeeded", is_terminal: true }))
      .on("GET", DESIGN, () => made);
    renderWithProviders(
      <NewVoiceDialog forCharacter={{ ...forAlice, description: "Young adult female voice. Bright and quick." }} onClose={onClose} onCast={onCast} />,
    );
    expect(screen.getByRole("dialog", { name: "New voice for Alice" })).toBeInTheDocument();
    expect(screen.getByLabelText("voice name")).toHaveValue("Alice");
    expect(screen.getByLabelText("describe the voice")).toHaveValue("Young adult female voice. Bright and quick.");

    await click(user, "make 3 takes");
    expect(server.jsonBodyOf("POST", "/api/designs")).toEqual({
      name: "Alice",
      description: "Young adult female voice. Bright and quick.",
      takes: 3,
      for_character: ALICE,
    });
    expect(await screen.findByText(/designing take 1 of 3/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "close (keeps going)" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: "make the missing takes" })).not.toBeInTheDocument();

    running = false;
    made = { ...made, takes: [makeTake(1, { wpm: 240, in_pace: false }), makeTake(2), makeTake(3)], recommended: 2, live_job_id: null, incomplete: false };
    const second = await screen.findByRole("listitem", { name: "take 2" }, { timeout: 5000 });
    expect(within(second).getByText("recommended")).toBeInTheDocument();
    expect(within(second).getByText("natural pace, every word clear")).toBeInTheDocument();
    expect(second.querySelector("audio")).toHaveAttribute("src", `${DESIGN}/takes/2.wav`);

    await user.click(within(second).getByRole("button", { name: "keep this one" }));
    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(server.jsonBodyOf("POST", "/keep")).toEqual({ take: 2, name: "Alice" });
    expect(server.jsonBodyOf("POST", "/assignment/cast")).toEqual({ character_id: "alice", voice_id: "v-new" });
    expect(onCast).toHaveBeenCalledWith("alice", castWith("v-new"));
  }, 15000);

  it("a refused cast keeps the window open and tries only the cast again", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const server = serve().get(DESIGN, makeDesign({ for_character: ALICE }));
    server.error("POST", "/api/books/b1/assignment/cast", 409, "render_active", "a render job for 'b1' is running");
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={onClose} />);

    await user.click(within(await takeRow(1)).getByRole("button"));
    expect(await screen.findByText(/It isn't Alice's voice yet/)).toHaveTextContent("Saved Old janitor to your voices.");
    expect(screen.getByText(/A recording is running for this book/)).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();

    server.post("/api/books/b1/assignment/cast", castWith("v-new"));
    await clickNext(user, "try again");
    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(count(server, "POST", `${DESIGN}/keep`)).toBe(1);
    expect(count(server, "POST", "/api/books/b1/assignment/cast")).toBe(2);
  });

  it("a book that was never cast says so in plain words", async () => {
    const user = userEvent.setup();
    const server = serve().get(DESIGN, makeDesign({ for_character: ALICE }));
    server.error("POST", "/api/books/b1/assignment/cast", 409, "not_cast", "book 'b1' has no saved cast yet");
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={() => {}} />);
    await user.click(within(await takeRow(1)).getByRole("button"));
    expect(await screen.findByText("The voices haven't been cast for this book yet.")).toBeInTheDocument();
  });

  it("without a character it says the voice is saved and stays open", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const server = serve().get(DESIGN, makeDesign());
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={onClose} />);
    await user.click(within(await takeRow(1)).getByRole("button"));
    expect(await screen.findByText(/Cast it on any character/)).toHaveTextContent("Saved Old janitor.");
    expect(onClose).not.toHaveBeenCalled();
    expect(server.calls.some((c) => c.url.includes("/assignment/cast"))).toBe(false);
    await click(user, "done");
    expect(onClose).toHaveBeenCalled();
  });

  it("a failed job explains itself, keeps its takes, and makes only the missing ones", async () => {
    const user = userEvent.setup();
    const stopped = makeDesign({ takes: [makeTake(1)], recommended: 1, incomplete: true });
    let now: DesignOut = { ...stopped, live_job_id: "job-d" };
    const server = serve()
      .on("GET", DESIGN, () => now)
      .on("GET", "/api/jobs/job-d", () => {
        now = stopped;
        return designJob({ state: "failed", is_terminal: true, error: "worker failed to load: CUDA out of memory" });
      })
      .get("/api/jobs/job-e", designJob({ job_id: "job-e", progress_text: "designing take 2 of 3" }));
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={() => {}} />);

    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText("The takes it finished are still here.")).toBeInTheDocument();
    expect(screen.getByRole("listitem", { name: "take 1" })).toBeInTheDocument();

    server.on("POST", `${DESIGN}/resume`, () => {
      now = { ...stopped, live_job_id: "job-e" };
      return jsonResponse({ design: now, job: designJob({ job_id: "job-e" }) }, 202);
    });
    await clickNext(user, "make the missing takes");
    expect(await screen.findByText(/designing take 2 of 3/)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "close (keeps going)" })).toBeInTheDocument();
  });

  it("a design that is gone is a plain message, whatever the id", async () => {
    const server = serve();
    server.error("GET", "/api/designs/unfinished", 404, "not_found", "invalid design id 'unfinished'");
    renderWithProviders(<NewVoiceDialog designId="unfinished" onClose={() => {}} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("These takes can't be found.");
    expect(screen.getByRole("button", { name: "close" })).toBeEnabled();
  });

  it("the suggested description may arrive late, but never over something typed", async () => {
    const user = userEvent.setup();
    serve();
    const at = (description?: string) => (
      <NewVoiceDialog forCharacter={{ ...forAlice, description }} onClose={() => {}} />
    );
    const { rerender } = renderWithProviders(at());
    const box = screen.getByLabelText("describe the voice");
    rerender(at("Adult female voice. Calm."));
    expect(box).toHaveValue("Adult female voice. Calm.");
    await user.clear(box);
    await user.type(box, "Sharp and cold");
    rerender(at("Adult female voice. Warm."));
    expect(box).toHaveValue("Sharp and cold");
  });

  it("back from a reopened design keeps its character, for the next takes and their cast", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const NEXT = "/api/designs/444444444444";
    const next = makeDesign({ design_id: "444444444444", name: "Alice", for_character: ALICE });
    const server = serve()
      .get(DESIGN, makeDesign({ name: "Alice, older", description: "Low and tired", for_character: ALICE }))
      .get(NEXT, next)
      .get("/api/jobs/job-d", designJob({ state: "succeeded", is_terminal: true }))
      .post("/api/designs", { design: next, job: designJob() }, 202)
      .post(`${NEXT}/keep`, makeVoice({ voice_id: "v-new" }), 201);
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={onClose} />);
    await takeRow(1);
    await click(user, "back");
    expect(screen.getByRole("dialog", { name: "New voice for Alice" })).toBeInTheDocument();
    expect(screen.getByLabelText("voice name")).toHaveValue("Alice, older");
    expect(screen.getByLabelText("describe the voice")).toHaveValue("Low and tired");

    await clickNext(user, "make 3 takes");
    expect(server.jsonBodyOf("POST", "/api/designs")).toMatchObject({ for_character: ALICE, description: "Low and tired" });
    await user.click(within(await takeRow(1)).getByRole("button", { name: "keep this one" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(server.jsonBodyOf("POST", "/assignment/cast")).toEqual({ character_id: "alice", voice_id: "v-new" });
  });

  describe("looking at someone's takes from a window of its own", () => {
    const janitor = makeDesign({ design_id: "111111111111" }); // for nobody
    const alices = makeDesign({ name: "Alice", description: "Low and tired", for_character: ALICE });
    const setup = () => {
      const server = serve()
        .get("/api/designs", { designs: [alices, janitor] })
        .get(DESIGN, alices)
        .get("/api/designs/111111111111", janitor)
        .post("/api/designs", { design: janitor, job: designJob() }, 202);
      renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
      return server;
    };
    const visit = async (user: User, name: string) => {
      const row = await screen.findByRole("listitem", { name });
      await waitOutDoubleClick();
      await user.click(within(row).getByRole("button", { name: "open" }));
      await takeRow(1);
      await clickNext(user, "back");
      await waitOutDoubleClick();
    };

    it("never puts what was already typed on their character", async () => {
      const user = userEvent.setup();
      const server = setup();
      await user.type(screen.getByLabelText("voice name"), "Mine");
      await user.type(screen.getByLabelText("describe the voice"), "Bright");
      await visit(user, "Alice");
      expect(screen.getByRole("dialog", { name: "New voice" })).toBeInTheDocument();
      expect(screen.getByLabelText("voice name")).toHaveValue("Mine");
      expect(screen.getByLabelText("describe the voice")).toHaveValue("Bright");
      await click(user, "make 3 takes");
      await waitFor(() => expect(count(server, "POST", "/api/designs")).toBe(1));
      expect(server.jsonBodyOf("POST", "/api/designs")).not.toHaveProperty("for_character");
    }, 15000);

    it("nor a clip that was already chosen", async () => {
      const user = userEvent.setup();
      const server = setup();
      await user.type(screen.getByLabelText("voice name"), "My uncle");
      await fillClone(user);
      await user.click(screen.getByRole("tab", { name: "Describe" }));
      await visit(user, "Alice");
      await user.click(screen.getByRole("tab", { name: "Clone" }));
      await click(user, "clone and hear it");
      await clickNext(user, "save voice");
      expect(await screen.findByText(/Cast it on any character/)).toBeInTheDocument();
      expect(server.calls.some((c) => c.url.includes("/assignment/cast"))).toBe(false);
    }, 15000);

    it("from an untouched window keeps the character, says so, and can let them go", async () => {
      const user = userEvent.setup();
      const server = setup();
      await visit(user, "Alice");
      expect(screen.getByRole("dialog", { name: "New voice for Alice" })).toBeInTheDocument();
      expect(screen.getByText(/It will be Alice's voice/)).toBeInTheDocument();
      await click(user, "not for Alice");
      expect(screen.getByRole("dialog", { name: "New voice" })).toBeInTheDocument();
      expect(screen.getByLabelText("describe the voice")).toHaveValue("Low and tired");
      await click(user, "make 3 takes");
      await waitFor(() => expect(count(server, "POST", "/api/designs")).toBe(1));
      expect(server.jsonBodyOf("POST", "/api/designs")).not.toHaveProperty("for_character");
    }, 15000);

    it("casts a clone made next on that character, and forgets them after a voice for nobody", async () => {
      const user = userEvent.setup();
      const server = setup();
      await visit(user, "Alice");
      await visit(user, "Old janitor");
      expect(screen.getByRole("dialog", { name: "New voice" })).toBeInTheDocument();
      await visit(user, "Alice");
      await fillClone(user);
      await click(user, "clone and hear it");
      await clickNext(user, "save voice");
      await waitFor(() =>
        expect(server.jsonBodyOf("POST", "/assignment/cast")).toEqual({ character_id: "alice", voice_id: "v-new" }),
      );
    }, 15000);

    it("lets the character go when their design is discarded", async () => {
      const user = userEvent.setup();
      let designs = [alices];
      setup()
        .on("GET", "/api/designs", () => ({ designs }))
        .on("DELETE", DESIGN, () => {
          designs = [];
          return jsonResponse(null, 204);
        });
      await visit(user, "Alice");
      await click(user, "discard");
      await clickNext(user, "yes");
      expect(await screen.findByRole("dialog", { name: "New voice" })).toBeInTheDocument();
      expect(screen.getByLabelText("describe the voice")).toHaveValue("");
    }, 15000);
  });

  it.each([
    [422, "unknown_character", "unknown character in this attribution: alice", /Alice is no longer in this book/],
    [404, "not_found", "book 'b1' not found", /The book is no longer in your library/],
  ])("a cast that can never work (%i %s) says so and offers only done", async (status, code, message, says) => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const server = serve().get(DESIGN, makeDesign({ for_character: ALICE }));
    server.error("POST", "/api/books/b1/assignment/cast", status, code, message);
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={onClose} />);
    await user.click(within(await takeRow(1)).getByRole("button"));
    const line = await screen.findByText(says);
    expect(line).toHaveTextContent("Saved Old janitor to your voices.");
    expect(screen.queryByText(message)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "try again" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "close" })).not.toBeInTheDocument();
    await clickNext(user, "done");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("a book whose speakers were cleared is not a missing book: the cast can be tried again", async () => {
    const user = userEvent.setup();
    const server = serve().get(DESIGN, makeDesign({ for_character: ALICE }));
    server.error("POST", "/api/books/b1/assignment/cast", 404, "not_found", "book 'b1' has no attribution; run attribute first");
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={() => {}} />);
    await user.click(within(await takeRow(1)).getByRole("button"));
    expect(await screen.findByText("The speakers haven't been found in this book yet.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "try again" })).toBeEnabled();
  });

  it("a kept take is kept at once, not only after the design is read again", async () => {
    const user = userEvent.setup();
    let reads = 0;
    const server = serve().on("GET", DESIGN, () => (++reads === 1 ? makeDesign() : new Promise(() => {})));
    renderWithProviders(<NewVoiceDialog designId={ID} onClose={() => {}} />);
    const row = await takeRow(1);
    await user.click(within(row).getByRole("button", { name: "keep this one" }));
    await screen.findByText(/Cast it on any character/);
    expect(within(row).getByText("kept")).toBeInTheDocument();
    expect(within(row).queryByRole("button")).not.toBeInTheDocument();
    expect(count(server, "POST", `${DESIGN}/keep`)).toBe(1);
  });
});

describe("New voice window: moving between steps", () => {
  const title = () => screen.getByRole("heading", { name: /New voice/ });

  it("a double click on back neither closes the window nor starts new takes", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const server = serve().get(DESIGN, makeDesign({ for_character: ALICE }));
    server.post("/api/designs", { design: makeDesign(), job: designJob() }, 202);
    renderWithProviders(
      <NewVoiceDialog forCharacter={{ ...forAlice, description: "Low" }} designId={ID} onClose={onClose} />,
    );
    await takeRow(1);
    const back = screen.getByRole("button", { name: "back" });
    await user.click(back);
    expect(back).not.toBeInTheDocument(); // never the same button under a new name
    expect(title()).toHaveFocus();
    // the second click lands wherever the new step's buttons are
    await click(user, "make 3 takes");
    await click(user, "cancel");
    expect(count(server, "POST", "/api/designs")).toBe(0);
    expect(onClose).not.toHaveBeenCalled();
  });

  it("a double click on open never keeps a take nobody heard", async () => {
    const user = userEvent.setup();
    const mine = makeDesign({ name: "Alice", for_character: ALICE });
    const server = serve().get("/api/designs", { designs: [mine] }).get(DESIGN, mine);
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await click(user, "open");
    const row = await screen.findByRole("listitem", { name: "take 1" });
    await user.click(within(row).getByRole("button", { name: "keep this one" }));
    expect(count(server, "POST", `${DESIGN}/keep`)).toBe(0);
    await user.click(within(await takeRow(1)).getByRole("button", { name: "keep this one" }));
    await waitFor(() => expect(count(server, "POST", `${DESIGN}/keep`)).toBe(1));
  });

  it("a second Enter never saves a clone nobody heard, nor closes the window", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const server = serve();
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={onClose} />);
    await fillClone(user);
    screen.getByRole("button", { name: "clone and hear it" }).focus();
    await user.keyboard("{Enter}");
    await screen.findByRole("button", { name: "save voice" });
    expect(title()).toHaveFocus();
    await waitOutDoubleClick();
    await user.keyboard("{Enter}");
    expect(count(server, "POST", `${DRAFT}/save`)).toBe(0);

    screen.getByRole("button", { name: "try a different clip" }).focus();
    await user.keyboard("{Enter}");
    await waitOutDoubleClick();
    await user.keyboard("{Enter}");
    expect(onClose).not.toHaveBeenCalled();
    await user.keyboard("{Escape}"); // focus stayed inside, so Esc still works
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("the focus is not left on a button that went dead while it waits", async () => {
    const user = userEvent.setup();
    const server = serve();
    let refuse = () => {};
    const waiting = new Promise<void>((r) => (refuse = r));
    server.on("POST", "/api/designs", async () => {
      await waiting;
      return errorResponse(500, "internal", "boom");
    });
    renderWithProviders(<NewVoiceDialog forCharacter={{ ...forAlice, description: "Low" }} onClose={() => {}} />);
    await click(user, "make 3 takes");
    expect(await screen.findByRole("button", { name: "starting…" })).toBeDisabled();
    expect(title()).toHaveFocus();
    refuse();
    expect(await screen.findByText("couldn't start")).toBeInTheDocument();
    expect(title()).toHaveFocus();
  });
});

describe("New voice window: unfinished voices", () => {
  const janitor = makeDesign({ design_id: "111111111111" });
  const alices = makeDesign({ design_id: "222222222222", name: "Alice", for_character: ALICE, incomplete: true, takes: [] });
  const bobs = makeDesign({
    design_id: "333333333333",
    name: "Bob",
    for_character: { ...ALICE, character_id: "bob", name: "Bob" },
    live_job_id: "job-b",
  });

  it("without a character lists them all, saying who each is for and where it stands", async () => {
    serve().get("/api/designs", { designs: [janitor, alices, bobs] });
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    const list = await screen.findByRole("list", { name: "unfinished voices" });
    expect(within(list).getByRole("listitem", { name: "Old janitor" })).toHaveTextContent("3 takes ready");
    const alice = within(list).getByRole("listitem", { name: "Alice" });
    expect(alice).toHaveTextContent("stopped early");
    expect(alice).toHaveTextContent("for Alice, Night Train");
    const bob = within(list).getByRole("listitem", { name: "Bob" });
    expect(bob).toHaveTextContent("being made");
    expect(within(bob).getByRole("button", { name: "discard" })).toBeDisabled();
  });

  it("in a character's window lists only theirs, and opening one casts it on them", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const mine = makeDesign({ name: "Alice", for_character: ALICE });
    const other = { ...bobs, for_character: { ...ALICE, book_id: "b2" } }; // same id in another book
    const server = serve().get("/api/designs", { designs: [janitor, mine, other] }).get(DESIGN, mine);
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={onClose} />);
    const list = await screen.findByRole("list", { name: "unfinished voices" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(1);
    await user.click(within(list).getByRole("button", { name: "open" }));
    await user.click(within(await takeRow(3)).getByRole("button"));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(server.jsonBodyOf("POST", "/assignment/cast")).toEqual({ character_id: "alice", voice_id: "v-new" });
  });

  it("discard asks once inline, then drops the row", async () => {
    const user = userEvent.setup();
    let designs = [janitor];
    const server = serve()
      .on("GET", "/api/designs", () => ({ designs }))
      .on("DELETE", "/api/designs/111111111111", () => {
        designs = [];
        return jsonResponse(null, 204);
      });
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await click(user, "discard");
    expect(screen.getByText(/discard for good\?/)).toBeInTheDocument();
    await click(user, "no");
    expect(count(server, "DELETE", "/api/designs/111111111111")).toBe(0);
    await click(user, "discard");
    await clickNext(user, "yes");
    await waitFor(() => expect(screen.queryByRole("list", { name: "unfinished voices" })).not.toBeInTheDocument());
  });

  it("a double click on discard is not a yes", async () => {
    const user = userEvent.setup();
    const server = serve().get("/api/designs", { designs: [janitor] });
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await click(user, "discard");
    await click(user, "yes");
    expect(count(server, "DELETE", "/api/designs/111111111111")).toBe(0);
    expect(screen.getByRole("button", { name: "yes" })).toBeInTheDocument();
  });

  it("a discard that finishes late never takes the focus from what is being typed", async () => {
    const user = userEvent.setup();
    let designs = [janitor, alices];
    let finish = () => {};
    serve()
      .on("GET", "/api/designs", () => ({ designs }))
      .on("DELETE", "/api/designs/111111111111", () =>
        new Promise((resolve) => {
          finish = () => {
            designs = [alices];
            resolve(jsonResponse(null, 204));
          };
        }),
      );
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await user.click(within(await screen.findByRole("listitem", { name: "Old janitor" })).getByRole("button", { name: "discard" }));
    await clickNext(user, "yes");
    expect(screen.getByRole("button", { name: "yes" })).toHaveFocus(); // Esc still works while it waits
    const box = screen.getByLabelText("describe the voice");
    await user.click(box);
    await user.keyboard("A gruff");
    finish();
    await waitFor(() => expect(screen.queryByRole("listitem", { name: "Old janitor" })).not.toBeInTheDocument());
    await user.keyboard(" man");
    expect(box).toHaveFocus();
    expect(box).toHaveValue("A gruff man");
  });

  it("a refused discard says why, not that a series exists", async () => {
    const user = userEvent.setup();
    const server = serve().get("/api/designs", { designs: [janitor] });
    server.error("DELETE", "/api/designs/111111111111", 409, "conflict", "the takes are being made");
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await click(user, "discard");
    await clickNext(user, "yes");
    expect(await screen.findByRole("alert")).toHaveTextContent("It can't be discarded: it is being made");
    await waitFor(() => expect(screen.getByRole("button", { name: "discard" })).toHaveFocus());
  });

  it("discarding by keyboard keeps the focus in the window and says it is done", async () => {
    const user = userEvent.setup();
    let designs = [janitor, alices];
    serve()
      .on("GET", "/api/designs", () => ({ designs }))
      .on("DELETE", /^\/api\/designs\//, (url) => {
        designs = designs.filter((d) => !url.pathname.endsWith(d.design_id));
        return jsonResponse(null, 204);
      });
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    const row = (name: string) => screen.findByRole("listitem", { name });
    const said = screen.getByRole("status");
    expect(said).toBeEmptyDOMElement();
    within(await row("Old janitor")).getByRole("button", { name: "discard" }).focus();
    await user.keyboard("{Enter}");
    await user.click(screen.getByRole("button", { name: "no" }));
    expect(within(await row("Old janitor")).getByRole("button", { name: "discard" })).toHaveFocus();

    await user.keyboard("{Enter}");
    await waitOutDoubleClick();
    await user.keyboard("{Enter}"); // "yes" has the focus
    await waitFor(() => expect(screen.queryByRole("listitem", { name: "Old janitor" })).not.toBeInTheDocument());
    expect(within(await row("Alice")).getByRole("button", { name: "open" })).toHaveFocus();
    expect(said).toHaveTextContent("Discarded Old janitor.");

    await click(user, "discard");
    await clickNext(user, "yes");
    await waitFor(() => expect(screen.queryByRole("list", { name: "unfinished voices" })).not.toBeInTheDocument());
    expect(screen.getByLabelText("describe the voice")).toHaveFocus();
    expect(said).toHaveTextContent("Discarded Alice.");
  });

  it("a discarded design is gone when it is opened again, whoever discarded it", async () => {
    const user = userEvent.setup();
    let designs = [janitor];
    const url = "/api/designs/111111111111";
    const server = serve()
      .on("GET", "/api/designs", () => ({ designs }))
      .get(url, janitor)
      .on("DELETE", url, () => {
        designs = [];
        server.error("GET", url, 404, "not_found", "no voice design '111111111111'");
        return jsonResponse(null, 204);
      });
    const { queryClient, unmount } = renderWithProviders(<NewVoiceDialog designId="111111111111" onClose={() => {}} />);
    await takeRow(1);
    await click(user, "back");
    await clickNext(user, "discard");
    await clickNext(user, "yes");
    await waitFor(() => expect(screen.queryByRole("list", { name: "unfinished voices" })).not.toBeInTheDocument());
    unmount();
    const again = renderWithProviders(<NewVoiceDialog designId="111111111111" onClose={() => {}} />, { queryClient });
    // not even until the server has answered
    expect(screen.queryByRole("button", { name: "keep this one" })).not.toBeInTheDocument();
    expect(await screen.findByText(/These takes can't be found/)).toBeInTheDocument();
    again.unmount();

    // discarded in another tab: the takes read earlier are still remembered here
    queryClient.setQueryData(["designs", "one", "111111111111"], janitor);
    renderWithProviders(<NewVoiceDialog designId="111111111111" onClose={() => {}} />, { queryClient });
    expect(await screen.findByText(/These takes can't be found/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "keep this one" })).not.toBeInTheDocument();
  });
});

describe("New voice window: clone", () => {
  it("clone, hear it, save, and the character has it", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onCast = vi.fn();
    const server = serve();
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={onClose} onCast={onCast} />);
    await user.click(screen.getByRole("tab", { name: "Clone" }));
    expect(screen.getByRole("button", { name: "clone and hear it" })).toBeDisabled();
    await fillClone(user);
    await user.type(screen.getByLabelText("what the clip says (optional)"), " Call me Alice. ");
    await click(user, "clone and hear it");

    // heard before anything is saved, without another click
    const sample = await screen.findByLabelText("sample");
    expect(sample.getAttribute("src")).toMatch(new RegExp(`^${DRAFT}/sample\\.wav\\?t=\\d+$`));
    expect(screen.getByText("Cloned from the clip and the words heard in it.")).toBeInTheDocument();
    expect(server.jsonBodyOf("POST", "/sample")).toEqual({ confirm_paid: false });
    const form = server.calls.find((c) => c.method === "POST" && c.url === DRAFTS)!.body as FormData;
    expect((form.get("file") as File).name).toBe("alice.wav");
    expect(form.get("name")).toBe("Alice");
    expect(form.get("consent")).toBe("true");
    expect(form.get("attested_by")).toBe("Tester");
    expect(form.get("transcript")).toBe("Call me Alice.");
    expect(form.get("engine")).toBeNull();
    expect(localStorage.getItem("seiyuu.attestedBy")).toBe("Tester");

    await clickNext(user, "save voice");
    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(server.jsonBodyOf("POST", "/save")).toEqual({ name: "Alice" });
    expect(server.jsonBodyOf("POST", "/assignment/cast")).toEqual({ character_id: "alice", voice_id: "v-new" });
    expect(onCast).toHaveBeenCalledWith("alice", castWith("v-new"));
  });

  it("a voice that can't be heard right now can still be saved", async () => {
    const user = userEvent.setup();
    const server = serve();
    server.error("POST", `${DRAFT}/sample`, 409, "gpu_busy", "a job holds the GPU", { kind: "render" });
    const { unmount } = renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await user.type(screen.getByLabelText("voice name"), "Alice");
    await fillClone(user);
    await click(user, "clone and hear it");
    expect(await screen.findByText(/Busy recording/)).toBeInTheDocument();
    await clickNext(user, "save voice");
    expect(await screen.findByText(/Cast it on any character/)).toHaveTextContent("Saved Alice.");
    expect(count(server, "POST", `${DRAFT}/sample`)).toBe(1); // one try, never a loop
    unmount();
    expect(count(server, "DELETE", DRAFT)).toBe(0); // it was saved: nothing to delete
  });

  it("asks for one sample even under StrictMode's double mount", async () => {
    const user = userEvent.setup();
    const server = serve();
    renderWithProviders(
      <StrictMode>
        <NewVoiceDialog forCharacter={forAlice} onClose={() => {}} />
      </StrictMode>,
    );
    await fillClone(user);
    await click(user, "clone and hear it");
    expect(await screen.findByLabelText("sample")).toBeInTheDocument();
    expect(count(server, "POST", `${DRAFT}/sample`)).toBe(1);
    expect(count(server, "DELETE", DRAFT)).toBe(0);
  });

  it("closing before saving deletes the draft", async () => {
    const user = userEvent.setup();
    const server = serve();
    const { unmount } = renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={() => unmount()} />);
    await fillClone(user);
    await click(user, "clone and hear it");
    await screen.findByLabelText("sample");
    await click(user, "esc");
    expect(count(server, "DELETE", DRAFT)).toBe(1);
  });

  it("a draft that arrives after the window closed is deleted too", async () => {
    const user = userEvent.setup();
    const server = serve();
    let reply = () => {};
    const waiting = new Promise<void>((r) => (reply = r));
    server.on("POST", DRAFTS, async () => {
      await waiting;
      return jsonResponse(draft(), 201);
    });
    const { unmount } = renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={() => {}} />);
    await fillClone(user);
    await click(user, "clone and hear it");
    unmount();
    reply();
    await waitFor(() => expect(count(server, "DELETE", DRAFT)).toBe(1));
  });

  it("a refused save keeps the draft; closing then deletes it", async () => {
    const user = userEvent.setup();
    const server = serve();
    server.error("POST", `${DRAFT}/save`, 500, "internal", "disk full");
    const { unmount } = renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={() => {}} />);
    await fillClone(user);
    await click(user, "clone and hear it");
    await clickNext(user, "save voice");
    expect(await screen.findByText("couldn't save it")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "save voice" })).toBeEnabled();
    expect(count(server, "DELETE", DRAFT)).toBe(0);
    unmount();
    expect(count(server, "DELETE", DRAFT)).toBe(1);
  });

  it("trying a different clip deletes the draft and keeps what was typed", async () => {
    const user = userEvent.setup();
    const server = serve();
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={() => {}} />);
    await fillClone(user);
    await user.type(screen.getByLabelText("what the clip says (optional)"), "Call me Alice.");
    await click(user, "clone and hear it");
    await clickNext(user, "try a different clip");
    expect(count(server, "DELETE", DRAFT)).toBe(1);
    expect(screen.getByLabelText("what the clip says (optional)")).toHaveValue("Call me Alice.");
    expect(screen.getByRole("checkbox", { name: /permission/ })).toBeChecked();
    expect(screen.getByRole("button", { name: "clone and hear it" })).toBeEnabled();
  });

  it("another clip needs its own words and permission; the same one, or the first, does not", async () => {
    const user = userEvent.setup();
    serve();
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={() => {}} />);
    await user.click(screen.getByRole("tab", { name: "Clone" }));
    const words = screen.getByLabelText("what the clip says (optional)");
    const permission = screen.getByRole("checkbox", { name: /permission/ });
    const a = new File(["wav"], "a.wav", { type: "audio/wav", lastModified: 1 });
    await user.type(words, "Hello from clip A");
    await user.type(screen.getByLabelText("your name"), "Tester");
    await user.upload(screen.getByLabelText("audio file"), a);
    expect(words).toHaveValue("Hello from clip A"); // typed before the first clip was chosen
    await user.click(permission);
    await user.upload(screen.getByLabelText("audio file"), new File(["wav"], "a.wav", { type: "audio/wav", lastModified: 1 }));
    expect(words).toHaveValue("Hello from clip A");
    expect(permission).toBeChecked();

    await user.upload(screen.getByLabelText("audio file"), new File(["wav"], "b.wav", { type: "audio/wav", lastModified: 1 }));
    expect(screen.getByLabelText("a recording of the voice")).toHaveValue("b.wav");
    expect(words).toHaveValue("");
    expect(permission).not.toBeChecked();
    expect(screen.getByLabelText("your name")).toHaveValue("Tester");
    expect(screen.getByLabelText("voice name")).toHaveValue("Alice");
  });

  it("a clip without usable words is refused without naming another engine", async () => {
    const user = userEvent.setup();
    const server = serve();
    server.error(
      "POST",
      DRAFTS,
      422,
      "invalid",
      "no speech was heard, and Breeze clones only from a clip together with its exact words. Use a clip of 5-30 s of clear speech (typing its transcript helps), or clone on qwen3tts",
    );
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={() => {}} />);
    await fillClone(user);
    await click(user, "clone and hear it");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Use a clip with 5 to 30 seconds of clear speech, or type what it says");
    expect(screen.queryByText(/qwen|breeze/i)).not.toBeInTheDocument();
  });

  it("a refused cast after saving a clone never saves twice", async () => {
    const user = userEvent.setup();
    const server = serve();
    let tries = 0;
    server.on("POST", "/api/books/b1/assignment/cast", () =>
      ++tries === 1 ? errorResponse(409, "render_active", "a render job for 'b1' is running") : castWith("v-new"),
    );
    const onClose = vi.fn();
    renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={onClose} />);
    await fillClone(user);
    await click(user, "clone and hear it");
    await clickNext(user, "save voice");
    expect(await screen.findByText(/It isn't Alice's voice yet/)).toBeInTheDocument();
    await clickNext(user, "try again");
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(count(server, "POST", `${DRAFT}/save`)).toBe(1);
    expect(count(server, "DELETE", DRAFT)).toBe(0);
  });

  it("the cast still goes through when the window goes away mid-save", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const server = serve();
    let reply = () => {};
    const waiting = new Promise<void>((r) => (reply = r));
    server.on("POST", `${DRAFT}/save`, async () => {
      await waiting;
      return jsonResponse({ ...makeVoice({ voice_id: "v-new" }), clone_note: null }, 201);
    });
    const { unmount } = renderWithProviders(<NewVoiceDialog forCharacter={forAlice} onClose={onClose} />);
    await fillClone(user);
    await click(user, "clone and hear it");
    await clickNext(user, "save voice");
    // it can't be closed by hand while the outcome is open
    expect(screen.queryByRole("button", { name: "esc" })).not.toBeInTheDocument();
    unmount();
    reply();
    await waitFor(() => expect(count(server, "POST", "/api/books/b1/assignment/cast")).toBe(1));
    await act(() => new Promise((r) => setTimeout(r, 20)));
    expect(onClose).not.toHaveBeenCalled(); // nothing left to close; another window may be open
    expect(count(server, "DELETE", DRAFT)).toBe(0);
  });
});

describe("New voice window: tabs and wording", () => {
  it("typed text and the chosen file survive switching tabs, by arrow key too", async () => {
    const user = userEvent.setup();
    serve();
    renderWithProviders(<NewVoiceDialog onClose={() => {}} />);
    await user.type(screen.getByLabelText("voice name"), "Elena");
    await user.type(screen.getByLabelText("describe the voice"), "Low and warm");
    await user.type(screen.getByLabelText("a line for it to say (optional)"), "Good evening.");
    await fillClone(user);
    await user.click(screen.getByRole("tab", { name: "Clone" }));
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "Describe" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel", { name: "Describe" })).toBeInTheDocument();
    expect(screen.getByLabelText("describe the voice")).toHaveValue("Low and warm");
    expect(screen.getByLabelText("a line for it to say (optional)")).toHaveValue("Good evening.");
    await user.keyboard("{ArrowRight}");
    expect(screen.getByLabelText("a recording of the voice")).toHaveValue("alice.wav");
    expect(screen.getByLabelText("your name")).toHaveValue("Tester");
    expect(screen.getByLabelText("voice name")).toHaveValue("Elena");
    expect(screen.getAllByRole("tab")).toHaveLength(2);
  });

  it("offers the quick draft only when the caller has one, and names the narrator as such", () => {
    serve();
    const narrator = { bookId: "b1", characterId: NARRATOR_ROW, name: "Narrator" };
    const { rerender } = renderWithProviders(<NewVoiceDialog forCharacter={narrator} onClose={() => {}} />);
    expect(screen.getByRole("dialog", { name: "New voice for the narrator" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Quick draft/ })).not.toBeInTheDocument();
    rerender(<NewVoiceDialog forCharacter={narrator} onClose={() => {}} onQuickDraft={() => {}} />);
    expect(screen.getByRole("button", { name: "Quick draft (Kokoro)…" })).toBeInTheDocument();
  });

  it("rewords the server's clone notes", () => {
    expect(plainCloneNote("cloned from the clip and your transcript")).toBe("Cloned from the clip and the words you typed.");
    expect(plainCloneNote("couldn't transcribe the clip (boom (x)), so it clones from the sound alone")).toBe(
      "The words in the clip couldn't be made out, so it clones from the sound alone.",
    );
    expect(clipNeedsWords(new ApiError(422, "invalid", "file too large"))).toBe(false);
  });
});
