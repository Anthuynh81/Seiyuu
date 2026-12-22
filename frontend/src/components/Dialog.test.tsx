import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { waitOutDoubleClick } from "../test/utils";
import { TalkDialog } from "./Dialog";

describe("TalkDialog", () => {
  it("renders an aria dialog named by its title, with body and footer", () => {
    render(
      <TalkDialog title="Delete book" onClose={() => {}} footer={<button>confirm delete</button>}>
        <p>everything under books/demo goes away</p>
      </TalkDialog>,
    );
    const dialog = screen.getByRole("dialog", { name: "Delete book" });
    expect(dialog).toBeInTheDocument();
    expect(screen.getByText("everything under books/demo goes away")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "confirm delete" })).toBeInTheDocument();
  });

  it("the esc key button and the Escape key both close a dismissable dialog", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    render(
      <TalkDialog title="Rename" onClose={onClose}>
        <p>body</p>
      </TalkDialog>,
    );
    await user.click(screen.getByRole("button", { name: "esc" }));
    expect(onClose).toHaveBeenCalledTimes(1);
    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it("dismissable=false removes the esc affordance and ignores the Escape key", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    render(
      <TalkDialog title="Rendering" onClose={onClose} dismissable={false}>
        <p>hold on</p>
      </TalkDialog>,
    );
    expect(screen.queryByRole("button", { name: "esc" })).not.toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(onClose).not.toHaveBeenCalled();
  });

  it("a new step takes the focus to the title and ignores the footer for a moment", async () => {
    const user = userEvent.setup();
    const onDone = vi.fn();
    const at = (step: string, busy = false) => (
      <TalkDialog title="New voice" step={step} busy={busy} onClose={() => {}} footer={<button disabled={busy} onClick={onDone}>done</button>}>
        <input aria-label="name" />
      </TalkDialog>
    );
    const { rerender } = render(at("one"));
    const title = screen.getByRole("heading", { name: "New voice" });
    expect(title).not.toHaveFocus();
    await user.click(screen.getByRole("button", { name: "done" })); // opening it is not a step
    expect(onDone).toHaveBeenCalledTimes(1);

    rerender(at("two"));
    expect(title).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "done" }));
    expect(onDone).toHaveBeenCalledTimes(1);
    await waitOutDoubleClick();
    await user.click(screen.getByRole("button", { name: "done" }));
    expect(onDone).toHaveBeenCalledTimes(2);

    // a button that goes dead under the focus gives it up; a field being typed in keeps it
    rerender(at("two", true));
    expect(title).toHaveFocus();
    rerender(at("two"));
    screen.getByLabelText("name").focus();
    rerender(at("two", true));
    expect(screen.getByLabelText("name")).toHaveFocus();
  });

  it("a double click that lands beside the next, shorter step does not close the window; Escape does", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onTick = vi.fn();
    const at = (step: string) => (
      <TalkDialog title="New voice" step={step} onClose={onClose}>
        <input type="checkbox" onChange={onTick} />
      </TalkDialog>
    );
    const { rerender } = render(at("one"));
    const beside = document.querySelector(".overlay")!;
    rerender(at("two"));
    await user.click(beside);
    expect(onClose).not.toHaveBeenCalled();
    await user.click(screen.getByRole("checkbox")); // the body waits too
    expect(onTick).not.toHaveBeenCalled();
    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(1);
    await waitOutDoubleClick();
    await user.click(beside);
    expect(onClose).toHaveBeenCalledTimes(2);
  });
});
