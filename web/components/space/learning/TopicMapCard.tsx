'use client'

import { masteryTopicRoute } from '@/lib/learning-routes'

import Link from 'next/link'
import { useTranslation } from 'react-i18next'
import { CircleCheck, Route } from 'lucide-react'

import type { MasteryTopic } from '@/lib/learning-api'
import { outlineChapters } from '@/lib/mastery-outline'

import { topicDisplayName } from './format'
import { LearningCardContent } from '@/components/learning/LearningCard'

export function TopicMapCard({ topic }: { topic: MasteryTopic }) {
  const { t } = useTranslation()
  const { map, metadata } = topic
  const total = map.counts.total
  const mastered = map.counts.mastered
  const progress = total ? mastered / total : 0
  const chapters = outlineChapters(map)
  const sectionCount = chapters.reduce(
    (sum, chapter) => sum + chapter.sections.filter((section) => !section.implicit).length,
    0,
  )
  const displayName = topicDisplayName(topic, t)

  return (
    <Link
      href={masteryTopicRoute(topic.path_id, topic.content_workspace_id)}
      aria-label={t('Open {{name}}, {{mastered}} of {{total}} knowledge points complete', {
        name: displayName,
        mastered,
        total,
      })}
      className="mastery-map-card group block overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--card)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
    >
      <div className="flex items-center gap-3 p-4">
        <LearningCardContent
          title={displayName}
          subtitle={metadata.description || metadata.goal}
          icon={map.complete ? <CircleCheck size={19} /> : <Route size={19} />}
          updatedAt={topic.updated_at}
          progress={progress}
        />
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 border-t border-[var(--border)] px-4 py-3 text-[11px] text-[var(--muted-foreground)]">
        <span>{t('{{count}} chapters', { count: map.modules.length })}</span>
        {sectionCount > 0 && (
          <span>{t('{{count}} sections', { count: sectionCount })}</span>
        )}
        <span>
          {mastered}/{total} {t('knowledge points')}
        </span>
        <span>{t('{{count}} sessions', { count: topic.session_count })}</span>
      </div>
    </Link>
  )
}
