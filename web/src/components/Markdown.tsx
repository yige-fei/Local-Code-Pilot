import { memo, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { CodeFrame } from "./CodeBlock";

interface HastNode { type: string; value?: string; tagName?: string; properties?: { className?: unknown }; children?: HastNode[] }

function hastText(node: HastNode | undefined): string {
  if (!node) return "";
  if (node.type === "text") return node.value ?? "";
  return (node.children ?? []).map(hastText).join("");
}

const components: Components = {
  pre({ node, children }) {
    const code = (node as HastNode | undefined)?.children?.find((c) => c.tagName === "code");
    const classes = code?.properties?.className;
    const language = Array.isArray(classes)
      ? String(classes.find((c) => String(c).startsWith("language-")) ?? "").replace("language-", "")
      : "";
    // children is the highlighted <code> element; unwrap it into our frame.
    const inner = (children as { props?: { children?: ReactNode } } | undefined)?.props?.children;
    return <CodeFrame language={language} text={hastText(code).replace(/\n$/, "")}>{inner}</CodeFrame>;
  },
  a({ href, children }) {
    return <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
  },
  // Model output must not make the browser fetch remote images.
  img({ alt }) {
    return <span className="text-fg-subtle">[image{alt ? `: ${alt}` : ""}]</span>;
  },
};

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[[rehypeHighlight, { detect: false }]]}
        components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
});
