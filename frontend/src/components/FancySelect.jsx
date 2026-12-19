import React, { useMemo, useRef, useState } from 'react'
import { Search, X } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import {
  RadixSelect,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'

/**
 * Reusable Radix Select wrapper styled for Brevora's light and dark themes.
 * Supports flat options, grouped options, option icons/hints/badges, and optional search filtering.
 */
export function FancySelect({
  value,
  onValueChange,
  options = [],
  groups = null,
  placeholder = 'Select an option',
  disabled = false,
  searchable = false,
  searchPlaceholder = 'Search...',
  ariaLabel,
  title,
  triggerId,
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const searchInputRef = useRef(null)

  const flatOptions = useMemo(() => {
    if (groups && groups.length > 0) {
      return groups.flatMap((g) => g.options || [])
    }
    return options
  }, [groups, options])

  const selectedOption = useMemo(
    () => flatOptions.find((opt) => opt.value === value) || null,
    [flatOptions, value]
  )

  const filteredGroups = useMemo(() => {
    const q = query.trim().toLowerCase()
    const filterList = (list) => {
      if (!q) return list
      return list.filter((opt) =>
        `${opt.label} ${opt.hint || ''} ${opt.description || ''} ${opt.value}`
          .toLowerCase()
          .includes(q)
      )
    }

    if (groups && groups.length > 0) {
      return groups
        .map((g) => ({ ...g, options: filterList(g.options || []) }))
        .filter((g) => g.options.length > 0)
    }
    return [{ label: null, options: filterList(options) }].filter(
      (g) => g.options.length > 0
    )
  }, [groups, options, query])

  function handleOpenChange(nextOpen) {
    setOpen(nextOpen)
    if (!nextOpen) {
      setQuery('')
    } else if (searchable) {
      setTimeout(() => searchInputRef.current?.focus(), 20)
    }
  }

  const SelectedIcon = selectedOption?.icon

  return (
    <RadixSelect
      value={value}
      onValueChange={onValueChange}
      disabled={disabled}
      open={open}
      onOpenChange={handleOpenChange}
    >
      <SelectTrigger
        id={triggerId}
        aria-label={ariaLabel}
        title={title}
        disabled={disabled}
      >
        <SelectValue placeholder={placeholder}>
          {selectedOption ? (
            <span className="flex items-center gap-2 truncate">
              {SelectedIcon && (
                <SelectedIcon className="h-4 w-4 shrink-0 text-teal-dark dark:text-teal-light" />
              )}
              <span className="truncate font-medium">{selectedOption.label}</span>
              {selectedOption.isDefault && (
                <span className="rounded-md bg-mint px-1.5 py-0.5 text-[10px] font-semibold text-navy dark:bg-teal/20 dark:text-mint">
                  Default
                </span>
              )}
            </span>
          ) : (
            placeholder
          )}
        </SelectValue>
      </SelectTrigger>

      <SelectContent>
        {searchable && (
          <div
            className="sticky top-0 z-10 mb-1 border-b border-slate-200 bg-white pb-1.5 pt-0.5 dark:border-slate-800 dark:bg-slate-900"
            onPointerDown={(e) => e.stopPropagation()}
          >
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400 dark:text-slate-300" />
              <input
                ref={searchInputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key !== 'Escape') e.stopPropagation()
                }}
                placeholder={searchPlaceholder}
                aria-label={searchPlaceholder}
                className="h-8 w-full rounded-lg border border-slate-200 bg-slate-50 pl-8 pr-7 text-xs text-slate-900 placeholder:text-slate-400 focus:border-teal focus:outline-none focus:ring-1 focus:ring-teal dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder:text-slate-400"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => {
                    setQuery('')
                    searchInputRef.current?.focus()
                  }}
                  aria-label="Clear search"
                  className="absolute right-2 top-2 text-slate-400 hover:text-slate-600 dark:text-slate-300 dark:hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
        )}

        {filteredGroups.length === 0 ? (
          <div className="px-3 py-4 text-center text-xs text-slate-500 dark:text-slate-300">
            No matching options
          </div>
        ) : (
          filteredGroups.map((group, gIdx) => (
            <React.Fragment key={group.label || `group_${gIdx}`}>
              {gIdx > 0 && <SelectSeparator />}
              <SelectGroup>
                {group.label && <SelectLabel>{group.label}</SelectLabel>}
                {group.options.map((opt) => {
                  const OptIcon = opt.icon
                  return (
                    <SelectItem
                      key={opt.value}
                      value={opt.value}
                      disabled={Boolean(opt.disabled)}
                    >
                      <div className="flex w-full items-start justify-between gap-2.5">
                        <div className="flex min-w-0 items-start gap-2">
                          {OptIcon && (
                            <OptIcon className="mt-0.5 h-4 w-4 shrink-0 text-teal-dark dark:text-teal-light" />
                          )}
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-medium text-slate-900 dark:text-slate-100">
                                {opt.label}
                              </span>
                              {opt.isDefault && (
                                <Badge variant="default" className="px-1.5 py-0 text-[10px]">
                                  Default
                                </Badge>
                              )}
                            </div>
                            {(opt.hint || opt.description) && (
                              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-300">
                                {opt.hint || opt.description}
                              </p>
                            )}
                          </div>
                        </div>
                        {opt.badge && (
                          <Badge
                            variant={opt.badgeVariant || 'slate'}
                            className="shrink-0 px-2 py-0 text-[10px]"
                          >
                            {opt.badge}
                          </Badge>
                        )}
                      </div>
                    </SelectItem>
                  )
                })}
              </SelectGroup>
            </React.Fragment>
          ))
        )}
      </SelectContent>
    </RadixSelect>
  )
}
