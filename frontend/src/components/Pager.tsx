import { ChevronLeft, ChevronRight } from "lucide-react";

export function Pager({
  total,
  limit,
  offset,
  onChange,
}: {
  total: number;
  limit: number;
  offset: number;
  onChange: (offset: number) => void;
}) {
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.max(1, Math.ceil(total / limit));
  return (
    <nav className="pager" aria-label="Pagination">
      <span className="num">
        {total === 0 ? 0 : offset + 1}–{Math.min(offset + limit, total)} of {total}
      </span>
      <div className="actions">
        <button type="button" onClick={() => onChange(Math.max(0, offset - limit))} disabled={offset === 0}>
          <ChevronLeft className="icon" aria-hidden />
          Previous
        </button>
        <span className="num">
          Page {page} of {pages}
        </span>
        <button type="button" onClick={() => onChange(offset + limit)} disabled={offset + limit >= total}>
          Next
          <ChevronRight className="icon" aria-hidden />
        </button>
      </div>
    </nav>
  );
}
