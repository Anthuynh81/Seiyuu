import { type MouseEvent, type ReactNode, useLayoutEffect, useRef } from "react";
import { Dialog as AriaDialog, Heading, Modal, ModalOverlay } from "react-aria-components";

/** A double click started on one step must not reach what the next step puts there. */
export const STEP_GUARD_MS = 350;

/** Talkback modal: focus trap, Esc, and click-outside from react-aria; the .overlay/.dialog
    skin (raised surface, strong hairline, square corners) from the component layer. Header
    and footer are part of the grammar — every dialog names itself and ends in keys. */
export function TalkDialog({
  title,
  onClose,
  dismissable = true,
  children,
  footer,
  step,
  busy = false,
}: {
  title: ReactNode;
  /** omit to make the dialog non-dismissable (no esc key, no click-outside) */
  onClose?: () => void;
  dismissable?: boolean;
  children: ReactNode;
  footer?: ReactNode;
  /** for a window with steps, which one is showing: when it changes, the focus goes to the title
      and clicks are ignored for a moment, beside the window too. Give each step's footer buttons their own keys. */
  step?: string;
  /** something was sent and the button that sent it is disabled: it can't keep the focus */
  busy?: boolean;
}) {
  const canDismiss = dismissable && onClose !== undefined;
  const heading = useRef<HTMLHeadingElement>(null);
  const shown = useRef<string | null>(null); // null until the first step was drawn
  const changedAt = useRef(-Infinity);
  // Esc is only heard from inside the dialog, and the browser drops the focus to the page when
  // the focused button is removed or disabled
  useLayoutEffect(() => {
    if (step === undefined) return;
    const moved = shown.current !== null && shown.current !== step;
    shown.current = step;
    if (moved) changedAt.current = performance.now();
    if (moved || document.activeElement?.matches(":disabled")) heading.current?.focus();
  }, [step, busy]);
  const justChanged = () => performance.now() - changedAt.current < STEP_GUARD_MS;
  const guard = (e: MouseEvent) => {
    if (!justChanged()) return;
    e.stopPropagation();
    e.preventDefault(); // a tick box or a label acts without a handler of its own
  };
  return (
    <ModalOverlay
      isOpen
      isDismissable={canDismiss}
      isKeyboardDismissDisabled={!canDismiss}
      // the window is centred, so a shorter step can leave the pointer outside it
      shouldCloseOnInteractOutside={() => !justChanged()}
      onOpenChange={(open) => {
        if (!open) onClose?.();
      }}
      className="overlay on"
    >
      <Modal className="dialog">
        <AriaDialog className="dbody">
          <div className="dh">
            <Heading slot="title" className="dt" ref={heading} tabIndex={-1}>
              {title}
            </Heading>
            {canDismiss && (
              <button className="key quiet" onClick={onClose}>
                esc
              </button>
            )}
          </div>
          <div className="db" onClickCapture={guard}>
            {children}
          </div>
          {footer && (
            <div className="df" onClickCapture={guard}>
              {footer}
            </div>
          )}
        </AriaDialog>
      </Modal>
    </ModalOverlay>
  );
}
